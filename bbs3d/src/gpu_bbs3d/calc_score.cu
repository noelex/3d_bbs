#include <cfloat>
#include <climits>
#include <cmath>
#include <new>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <gpu_bbs3d/bbs3d.cuh>
#include <gpu_bbs3d/voxelmaps.cuh>
#include <gpu_bbs3d/stream_manager/check_error.cuh>
#include <discrete_transformation/discrete_transformation.hpp>

namespace gpu {
namespace {
constexpr int points_per_thread = 8;
constexpr int small_block_size = 128;
constexpr int large_block_size = 256;
constexpr int small_scan_capacity = small_block_size * points_per_thread;
constexpr int large_scan_capacity = large_block_size * points_per_thread;
constexpr std::size_t max_cache_bytes = 32 * 1024 * 1024;
constexpr float min_weighted_resolution = 1.0f;
constexpr int max_translation_cells = 1 << 18;
constexpr int coord_bits = 10;
constexpr int coord_bias = 1 << (coord_bits - 1);
constexpr unsigned coord_mask = (1u << coord_bits) - 1;
constexpr unsigned fallback_flag = 1u << 31;

__device__ __forceinline__ int decode_coord(unsigned key) {
  return static_cast<int>(key & coord_mask) - coord_bias;
}

__device__ __forceinline__ Eigen::Matrix3f scoring_rotation(const AngularInfo& info, int roll, int pitch, int yaw) {
  const Eigen::AngleAxisf rz(yaw * info.rpy_res.z() + info.min_rpy.z(), Eigen::Vector3f::UnitZ());
  const Eigen::AngleAxisf ry(pitch * info.rpy_res.y() + info.min_rpy.y(), Eigen::Vector3f::UnitY());
  const Eigen::AngleAxisf rx(roll * info.rpy_res.x() + info.min_rpy.x(), Eigen::Vector3f::UnitX());
  return (rz * ry * rx).toRotationMatrix();
}

__device__ __forceinline__ float quantization_guard(const Eigen::Vector3f& point, float max_translation, float inv_resolution) {
  // Cover rounding in both rotation evaluations and the translation addition.
  return 16 * FLT_EPSILON * (max_translation + point.cwiseAbs().sum() * inv_resolution + 1.0f);
}

__device__ __forceinline__ std::uint32_t linear_index(
  const DenseVoxelGrid& grid, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
  return (z * grid.height + y) * grid.width + x;
}

__device__ __forceinline__ bool dense_hit_linear(const DenseVoxelGrid& grid, const std::uint32_t* words, std::uint32_t index) {
  return (words[grid.word_offset + index / 32] >> (index % 32)) & 1u;
}

__device__ __forceinline__ bool dense_hit(const DenseVoxelGrid& grid, const std::uint32_t* words, int x, int y, int z) {
  // Unsigned offsets let the extent checks reject coordinates below the grid origin.
  const auto dx = std::uint32_t(x) - std::uint32_t(grid.min_x);
  const auto dy = std::uint32_t(y) - std::uint32_t(grid.min_y);
  const auto dz = std::uint32_t(z) - std::uint32_t(grid.min_z);
  if (dx >= grid.width || dy >= grid.height || dz >= grid.depth) return false;
  return dense_hit_linear(grid, words, linear_index(grid, dx, dy, dz));
}

template <bool PruneBelowMinimum, typename HitVoxel>
__device__ __forceinline__ bool score_weighted_cells(
  const uint2* cells, int count, int max_misses, HitVoxel hit, int& score, int& misses) {
  for (int i = 0; i < count; ++i) {
    const uint2 cell = cells[i];
    if (hit(cell.x)) {
      score += cell.y;
    } else {
      misses += cell.y;
      if (PruneBelowMinimum && misses > max_misses) return false;
    }
  }
  return true;
}

template <int BlockSize>
__global__ void build_weighted_scan(
  const Eigen::Vector3f* points,
  int num_points,
  const AngularInfo* angular_info,
  float inv_resolution,
  float max_translation,
  int pitches,
  int yaws,
  uint2* cells,
  WeightedScanCounts* counts) {
  constexpr int scan_capacity = BlockSize * points_per_thread;
  using Sort = cub::BlockRadixSort<unsigned, BlockSize, points_per_thread>;
  using Scan = cub::BlockScan<int, BlockSize>;
  __shared__ union {
    typename Sort::TempStorage sort;
    typename Scan::TempStorage scan;
  } scratch;
  __shared__ float shared_rotation[9];
  __shared__ unsigned sorted[scan_capacity];

  // One rotation per block. The sorted keys place boundary points after the weighted cells.
  const int angle = blockIdx.x;
  if (threadIdx.x == 0) {
    const auto rotation = scoring_rotation(*angular_info, angle / (pitches * yaws), (angle / yaws) % pitches, angle % yaws);
    for (int i = 0; i < 9; ++i) shared_rotation[i] = rotation.data()[i];
  }
  __syncthreads();

  const Eigen::Map<const Eigen::Matrix3f> rotation(shared_rotation);
  unsigned keys[points_per_thread];
  const int first = threadIdx.x * points_per_thread;
  for (int i = 0; i < points_per_thread; ++i) {
    const int id = first + i;
    if (id >= num_points) {
      keys[i] = ~0u;
      continue;
    }
    const Eigen::Vector3f& point = points[id];
    const Eigen::Vector3f scaled = (rotation * point) * inv_resolution;
    const Eigen::Vector3f floored = scaled.array().floor();
    // Keep the original point when rounding could move it across a boundary after translation.
    const float guard = quantization_guard(point, max_translation, inv_resolution);
    const Eigen::Vector3f fraction = scaled - floored;
    if ((fraction.array() <= guard).any() || (fraction.array() >= 1.0f - guard).any() ||
        !(floored.array() >= -coord_bias).all() || !(floored.array() < coord_bias).all()) {
      keys[i] = fallback_flag | id;
    } else {
      const Eigen::Vector3i coord = floored.cast<int>();
      keys[i] = unsigned(coord.x() + coord_bias) | (unsigned(coord.y() + coord_bias) << coord_bits) |
                (unsigned(coord.z() + coord_bias) << (2 * coord_bits));
    }
  }
  Sort(scratch.sort).Sort(keys);
  for (int i = 0; i < points_per_thread; ++i) sorted[first + i] = keys[i];
  __syncthreads();

  int group_count = 0;
  int weights[points_per_thread];
  for (int i = 0; i < points_per_thread; ++i) {
    const int id = first + i;
    const unsigned key = keys[i];
    weights[i] = 0;
    if (id >= num_points || (id > 0 && key == sorted[id - 1])) continue;
    int end = id + 1;
    while (end < num_points && sorted[end] == key) ++end;
    weights[i] = end - id;
    ++group_count;
  }
  int offset, total;
  Scan(scratch.scan).ExclusiveSum(group_count, offset, total);
  if (threadIdx.x == 0) {
    int weighted = total;
    if (sorted[0] & fallback_flag) {
      weighted = 0;
    } else if (sorted[num_points - 1] & fallback_flag) {
      int begin = 1;
      int end = num_points - 1;
      while (begin < end) {
        const int mid = begin + (end - begin) / 2;
        if (sorted[mid] & fallback_flag) end = mid;
        else begin = mid + 1;
      }
      // Each fallback key encodes a unique point, so compaction keeps every entry in the suffix.
      weighted -= num_points - begin;
    }
    counts[angle] = {total, weighted};
  }
  auto* row = cells + angle * scan_capacity;
  for (int i = 0; i < points_per_thread; ++i) {
    if (!weights[i]) continue;
    const unsigned key = keys[i];
    row[offset++] = (key & fallback_flag) ? make_uint2(key & ~fallback_flag, 0) : make_uint2(key, weights[i]);
  }
}

struct ScanExtrema {
  int min_x, min_y, min_z;
  int max_x, max_y, max_z;
};

struct MergeExtrema {
  __device__ ScanExtrema operator()(const ScanExtrema& a, const ScanExtrema& b) const {
    return {min(a.min_x, b.min_x), min(a.min_y, b.min_y), min(a.min_z, b.min_z),
            max(a.max_x, b.max_x), max(a.max_y, b.max_y), max(a.max_z, b.max_z)};
  }
};

// Number of positions for the lower end of an inclusive scan interval inside a grid axis.
__device__ std::uint32_t valid_origin_count(std::uint32_t size, int min_coord, int max_coord) {
  const auto span = std::uint32_t(max_coord) - std::uint32_t(min_coord);
  return span < size ? size - span : 0;
}

template <int BlockSize>
__global__ void linearize_weighted_scan(
  const uint2* cells,
  const WeightedScanCounts* counts,
  DenseVoxelGrid grid,
  uint2* linear_cells,
  LinearScanBounds* bounds) {
  constexpr int scan_capacity = BlockSize * points_per_thread;
  using Reduce = cub::BlockReduce<ScanExtrema, BlockSize>;
  __shared__ typename Reduce::TempStorage scratch;
  const int angle = blockIdx.x;
  const int cell_offset = bounds[angle].cell_offset;
  if (cell_offset < 0) return;

  const auto* row = cells + angle * scan_capacity;
  auto* out = linear_cells + cell_offset;
  ScanExtrema extent{INT_MAX, INT_MAX, INT_MAX, INT_MIN, INT_MIN, INT_MIN};
  for (int i = threadIdx.x; i < counts[angle].weighted; i += BlockSize) {
    const uint2 cell = row[i];
    const int x = decode_coord(cell.x);
    const int y = decode_coord(cell.x >> coord_bits);
    const int z = decode_coord(cell.x >> (2 * coord_bits));
    // Keep the offset modulo 2^32. Adding it to a checked candidate base yields the in-grid index.
    out[i] = make_uint2(linear_index(grid, x, y, z), cell.y);
    extent = MergeExtrema{}(extent, {x, y, z, x, y, z});
  }
  const auto full = Reduce(scratch).Reduce(extent, MergeExtrema{});
  if (threadIdx.x == 0) {
    bounds[angle] = {full.min_x, full.min_y, full.min_z,
                     valid_origin_count(grid.width, full.min_x, full.max_x),
                     valid_origin_count(grid.height, full.min_y, full.max_y),
                     valid_origin_count(grid.depth, full.min_z, full.max_z), cell_offset};
  }
}

struct LinearScanCache {
  int level;
  const uint2* cells;
  const LinearScanBounds* bounds;
};
}  // namespace

template <bool PruneBelowMinimum, bool StopAtEmptyBucket, bool EnableDense, int ScanCapacity = 0, bool EnableLinear = false>
__global__ void calc_scores_kernel(
  const thrust::device_ptr<Eigen::Vector4i*> multi_buckets_ptrs,
  const thrust::device_ptr<VoxelMapInfo> voxelmap_info_ptr,
  const thrust::device_ptr<AngularInfo> d_ang_info_vec_ptr,
  thrust::device_ptr<DiscreteTransformation<float>> trans_ptr,
  size_t transset_size,
  const thrust::device_ptr<Eigen::Vector3f> points_ptr,
  size_t num_points,
  int max_misses,
  int* scores,
  const std::uint32_t* dense_words,
  const WeightedScanLevel* weighted_levels,
  const uint2* weighted_cells,
  const WeightedScanCounts* weighted_counts,
  LinearScanCache linear) {
  const size_t pose_index = threadIdx.x + blockIdx.x * blockDim.x;
  if (pose_index >= transset_size) {
    return;
  }

  const DiscreteTransformation<float>& trans = *thrust::raw_pointer_cast(trans_ptr + pose_index);
  const VoxelMapInfo& voxelmap_info = *thrust::raw_pointer_cast(voxelmap_info_ptr + trans.level);
  const AngularInfo& ang_info = *thrust::raw_pointer_cast(d_ang_info_vec_ptr + trans.level);
  const auto& dense = voxelmap_info.dense;
  const bool use_dense = EnableDense && dense.width > 0;
  const Eigen::Vector4i* buckets = use_dense ? nullptr : thrust::raw_pointer_cast(multi_buckets_ptrs)[trans.level];
  const std::uint32_t num_buckets = voxelmap_info.num_buckets;
  const std::uint32_t bucket_count_reciprocal = voxelmap_info.bucket_count_reciprocal;

  const Eigen::Vector3f translation(trans.x * voxelmap_info.res, trans.y * voxelmap_info.res, trans.z * voxelmap_info.res);
  if (ScanCapacity > 0 && use_dense && weighted_levels[trans.level].first_angle >= 0) {
    const auto& metadata = weighted_levels[trans.level];
    const int angle = metadata.first_angle + (trans.roll * metadata.pitches + trans.pitch) * metadata.yaws + trans.yaw;
    const auto* cells = weighted_cells + angle * ScanCapacity;
    const auto counts = weighted_counts[angle];
    int score = 0;
    int misses = 0;
    const uint2* linear_row = nullptr;
    std::uint32_t linear_base = 0;
    if (EnableLinear && trans.level == linear.level) {
      const auto& bounds = linear.bounds[angle - metadata.first_angle];
      const auto x = std::uint32_t(trans.x) - std::uint32_t(dense.min_x);
      const auto y = std::uint32_t(trans.y) - std::uint32_t(dense.min_y);
      const auto z = std::uint32_t(trans.z) - std::uint32_t(dense.min_z);
      if (bounds.cell_offset >= 0 && x + std::uint32_t(bounds.min_x) < bounds.valid_x &&
          y + std::uint32_t(bounds.min_y) < bounds.valid_y && z + std::uint32_t(bounds.min_z) < bounds.valid_z) {
        linear_row = linear.cells + bounds.cell_offset;
        linear_base = linear_index(dense, x, y, z);
      }
    }
    const auto linear_hit = [&](unsigned offset) { return dense_hit_linear(dense, dense_words, linear_base + offset); };
    const auto checked_hit = [&](unsigned key) {
      const int x = decode_coord(key) + trans.x;
      const int y = decode_coord(key >> coord_bits) + trans.y;
      const int z = decode_coord(key >> (2 * coord_bits)) + trans.z;
      return dense_hit(dense, dense_words, x, y, z);
    };
    const bool viable = linear_row
      ? score_weighted_cells<PruneBelowMinimum>(linear_row, counts.weighted, max_misses, linear_hit, score, misses)
      : score_weighted_cells<PruneBelowMinimum>(cells, counts.weighted, max_misses, checked_hit, score, misses);
    if (!viable) {
      scores[pose_index] = -1;
      return;
    }
    if (counts.weighted < counts.total) {
      const Eigen::Matrix3f rotation = scoring_rotation(ang_info, trans.roll, trans.pitch, trans.yaw);
      for (int i = counts.weighted; i < counts.total; ++i) {
        const auto& point = thrust::raw_pointer_cast(points_ptr)[cells[i].x];
        const Eigen::Vector3f transed_point = rotation * point + translation;
        const Eigen::Vector3i coord = (transed_point.array() * voxelmap_info.inv_res).floor().cast<int>();
        if (dense_hit(dense, dense_words, coord.x(), coord.y(), coord.z())) {
          ++score;
        } else {
          ++misses;
          if (PruneBelowMinimum && misses > max_misses) {
            scores[pose_index] = -1;
            return;
          }
        }
      }
    }
    scores[pose_index] = score;
    return;
  }

  const Eigen::Matrix3f rotation = scoring_rotation(ang_info, trans.roll, trans.pitch, trans.yaw);
  int score = 0;
  for (size_t i = 0; i < num_points; i++) {
    const Eigen::Vector3f& point = thrust::raw_pointer_cast(points_ptr)[i];
    const Eigen::Vector3f transed_point = rotation * point + translation;

    const Eigen::Vector3i coord = (transed_point.array() * voxelmap_info.inv_res).floor().cast<int>();
    if (use_dense) {
      score += dense_hit(dense, dense_words, coord.x(), coord.y(), coord.z());
    } else {
      const std::uint32_t hash = voxel_hash(coord.x(), coord.y(), coord.z());

      // open addressing
      for (int j = 0; j < voxelmap_info.max_bucket_scan_count; j++) {
        const std::uint32_t probe_hash = hash + j;
        // floor((2^32 - 1) / num_buckets) underestimates the quotient by at most one after multiply-high.
        const std::uint32_t quotient = __umulhi(probe_hash, bucket_count_reciprocal);
        const std::uint32_t remainder = probe_hash - quotient * num_buckets;
        const std::uint32_t bucket_index = remainder >= num_buckets ? remainder - num_buckets : remainder;
        const Eigen::Vector4i bucket = buckets[bucket_index];

        if (StopAtEmptyBucket && bucket.w() == 0) {
          break;
        }

        if (bucket.x() != coord.x() || bucket.y() != coord.y() || bucket.z() != coord.z()) {
          continue;
        }

        if (bucket.w() == 1) {
          score++;
          break;
        }
      }
    }

    if (PruneBelowMinimum && static_cast<int>(i + 1) - score > max_misses) {
      // Even hitting every remaining point would leave the score below the CPU cutoff.
      scores[pose_index] = -1;
      return;
    }
  }
  scores[pose_index] = score;
}

namespace {
template <int ScanCapacity>
auto weighted_score_kernel(bool prune, bool linear) {
  if (linear) {
    return prune ? calc_scores_kernel<true, true, true, ScanCapacity, true>
                 : calc_scores_kernel<false, true, true, ScanCapacity, true>;
  }
  return prune ? calc_scores_kernel<true, true, true, ScanCapacity>
               : calc_scores_kernel<false, true, true, ScanCapacity>;
}
}  // namespace

bool BBS3D::calc_scores(
  const CandidateRange* ranges,
  std::size_t range_count,
  std::size_t candidate_count,
  thrust::device_vector<AngularInfo>& d_ang_info_vec,
  int minimum_score,
  ScoreBuffers& buffers) {
  if (buffers.candidates.size() < candidate_count) {
    const auto resize_device_buffers = [&buffers, candidate_count] {
      buffers.candidates.resize(candidate_count);
      buffers.scores.resize(candidate_count);
    };
    try {
      resize_device_buffers();
    } catch (const std::bad_alloc&) {
      if (buffers.linear_level < 0) throw;
      // Give the required scoring buffers priority over the optional linear cache.
      buffers.linear_level = -1;
      thrust::device_vector<uint2>().swap(buffers.linear_cells);
      thrust::device_vector<LinearScanBounds>().swap(buffers.linear_bounds);
      resize_device_buffers();
    }
    buffers.host_scores.resize(candidate_count);
  }
  const auto finish_batch = [this](cudaError_t status) {
    check_error << status;
    // Earlier transfers may still be using the batch buffers after a submission fails.
    const auto sync_status = cudaStreamSynchronize(stream);
    check_error << sync_status;
    return status == cudaSuccess && sync_status == cudaSuccess;
  };
  auto* device_candidates = thrust::raw_pointer_cast(buffers.candidates.data());
  for (std::size_t i = 0; i < range_count; ++i) {
    const auto& range = ranges[i];
    if (range.size == 0) continue;
    const auto upload_status = cudaMemcpyAsync(
      device_candidates + range.offset,
      range.data,
      sizeof(DiscreteTransformation<float>) * range.size,
      cudaMemcpyHostToDevice,
      stream);
    if (upload_status != cudaSuccess) return finish_batch(upload_status);
  }

  const size_t block_size = 32;
  const size_t num_blocks = (candidate_count + (block_size - 1)) / block_size;

  const int max_misses = static_cast<int>(src_points_.size()) - std::max(0, minimum_score);
  const bool stop_at_empty_bucket = voxelmaps_ptr_->can_stop_at_empty_bucket();
  const bool use_dense = voxelmaps_ptr_->has_dense_levels();
  auto score_kernel = use_dense
    ? (minimum_score > 0 ? calc_scores_kernel<true, true, true> : calc_scores_kernel<false, true, true>)
    : (minimum_score > 0
         ? (stop_at_empty_bucket ? calc_scores_kernel<true, true, false> : calc_scores_kernel<true, false, false>)
         : (stop_at_empty_bucket ? calc_scores_kernel<false, true, false> : calc_scores_kernel<false, false, false>));
  if (!buffers.weighted_cells.empty()) {
    const bool use_linear = buffers.linear_level >= 0;
    score_kernel = src_points_.size() <= small_scan_capacity
      ? weighted_score_kernel<small_scan_capacity>(minimum_score > 0, use_linear)
      : weighted_score_kernel<large_scan_capacity>(minimum_score > 0, use_linear);
  }
  const LinearScanCache linear{buffers.linear_level, thrust::raw_pointer_cast(buffers.linear_cells.data()),
                               thrust::raw_pointer_cast(buffers.linear_bounds.data())};
  score_kernel<<<num_blocks, block_size, 0, stream>>>(
    voxelmaps_ptr_->d_multi_buckets_ptrs_.data(),
    voxelmaps_ptr_->d_voxelmaps_info_.data(),
    d_ang_info_vec.data(),
    buffers.candidates.data(),
    candidate_count,
    d_src_points_.data(),
    src_points_.size(),
    max_misses,
    thrust::raw_pointer_cast(buffers.scores.data()),
    thrust::raw_pointer_cast(voxelmaps_ptr_->d_dense_words_.data()),
    thrust::raw_pointer_cast(buffers.weighted_levels.data()),
    thrust::raw_pointer_cast(buffers.weighted_cells.data()),
    thrust::raw_pointer_cast(buffers.weighted_counts.data()),
    linear);
  const auto launch_status = cudaGetLastError();
  if (launch_status != cudaSuccess) return finish_batch(launch_status);

  const auto download_status = cudaMemcpyAsync(
    buffers.host_scores.data(),
    thrust::raw_pointer_cast(buffers.scores.data()),
    sizeof(int) * candidate_count,
    cudaMemcpyDeviceToHost,
    stream);
  return finish_batch(download_status);
}

void BBS3D::prepare_weighted_scan(
  const std::vector<AngularInfo>& angular_info,
  const thrust::device_vector<AngularInfo>& device_angles,
  ScoreBuffers& buffers) {
  if (v_rate_ != 2.0f || src_points_.empty() || src_points_.size() > large_scan_capacity || !voxelmaps_ptr_->has_dense_levels()) return;

  const bool small_scan = src_points_.size() <= small_scan_capacity;
  const int block_size = small_scan ? small_block_size : large_block_size;
  const int scan_capacity = block_size * points_per_thread;
  const int max_angles = max_cache_bytes / (sizeof(uint2) * scan_capacity);

  // With binary subdivision, doubling this bound covers the translated cells at the next level.
  const auto bound = [](const std::pair<int, int>& range) {
    return std::max(std::abs(double(range.first)), std::abs(double(range.second)) + 1.0);
  };
  double max_translation = std::max({bound(init_tx_range_), bound(init_ty_range_), bound(init_tz_range_)});
  std::vector<WeightedScanLevel> levels(angular_info.size());
  Eigen::Array3i cumulative_turns = Eigen::Array3i::Ones();
  int num_angles = 0;
  for (int level = static_cast<int>(levels.size()) - 1; level >= 0; --level, max_translation *= 2.0) {
    const auto& map = voxelmaps_ptr_->voxelmaps_info_[level];
    if (map.res < min_weighted_resolution || max_translation > max_translation_cells) break;

    // Finer levels have at least as many rotations, so they cannot fit once the budget is reached.
    const auto divisions = angular_info[level].num_division.array();
    if ((divisions <= 0).any() || (divisions > max_angles / cumulative_turns).any()) break;
    cumulative_turns *= divisions;
    const auto turns = std::int64_t(cumulative_turns.x()) * cumulative_turns.y() * cumulative_turns.z();
    if (turns > max_angles - num_angles) break;

    // A power-of-two resolution makes the translation an exact shift in voxel coordinates.
    int exponent;
    if (map.dense.width == 0 || std::frexp(map.res, &exponent) != 0.5f || !std::isnormal(map.inv_res) ||
        max_translation * map.res > FLT_MAX) {
      continue;
    }
    const auto count = static_cast<int>(turns);
    levels[level] = {num_angles, cumulative_turns.y(), cumulative_turns.z(), count, static_cast<float>(max_translation)};
    num_angles += count;
  }
  if (num_angles == 0) return;

  try {
    // Publish the optional cache only after its CUDA work succeeds.
    thrust::device_vector<WeightedScanLevel> device_levels(levels.size());
    thrust::device_vector<uint2> cells(num_angles * scan_capacity);
    thrust::device_vector<WeightedScanCounts> counts(num_angles);
    auto status = cudaMemcpyAsync(
      thrust::raw_pointer_cast(device_levels.data()), levels.data(), sizeof(levels[0]) * levels.size(), cudaMemcpyHostToDevice, stream);
    const auto build = small_scan ? build_weighted_scan<small_block_size> : build_weighted_scan<large_block_size>;
    for (size_t level = 0; status == cudaSuccess && level < levels.size(); ++level) {
      const auto& layout = levels[level];
      if (layout.first_angle < 0) continue;
      build<<<layout.num_angles, block_size, 0, stream>>>(
        thrust::raw_pointer_cast(d_src_points_.data()),
        src_points_.size(),
        thrust::raw_pointer_cast(device_angles.data()) + level,
        voxelmaps_ptr_->voxelmaps_info_[level].inv_res,
        layout.max_translation,
        layout.pitches,
        layout.yaws,
        thrust::raw_pointer_cast(cells.data()) + layout.first_angle * scan_capacity,
        thrust::raw_pointer_cast(counts.data()) + layout.first_angle);
      status = cudaGetLastError();
    }
    const auto sync_status = cudaStreamSynchronize(stream);
    check_error << status;
    check_error << sync_status;
    if (status != cudaSuccess || sync_status != cudaSuccess) return;

    buffers.weighted_levels.swap(device_levels);
    buffers.weighted_cells.swap(cells);
    buffers.weighted_counts.swap(counts);
  } catch (const std::bad_alloc&) {
    // Keep the original scoring path if the optional cache does not fit in device memory.
    return;
  }
  prepare_linear_scan(levels, buffers);
}

void BBS3D::prepare_linear_scan(const std::vector<WeightedScanLevel>& levels, ScoreBuffers& buffers) {
  const auto weighted_bytes = buffers.weighted_cells.size() * sizeof(uint2) +
                              buffers.weighted_counts.size() * sizeof(WeightedScanCounts) +
                              buffers.weighted_levels.size() * sizeof(WeightedScanLevel);
  if (weighted_bytes >= max_cache_bytes) return;
  const auto available_bytes = max_cache_bytes - weighted_bytes;
  const bool small_scan = src_points_.size() <= small_scan_capacity;
  const int block_size = small_scan ? small_block_size : large_block_size;
  const int scan_capacity = block_size * points_per_thread;

  try {
    // Prefer the finest weighted level between the leaves and roots.
    for (std::size_t level = 1; level + 1 < levels.size(); ++level) {
      const auto& layout = levels[level];
      if (layout.first_angle < 0) continue;
      const auto bounds_bytes = std::size_t(layout.num_angles) * sizeof(LinearScanBounds);
      if (bounds_bytes >= available_bytes) continue;
      const auto max_entries = (available_bytes - bounds_bytes) / sizeof(uint2);

      const auto* counts = thrust::raw_pointer_cast(buffers.weighted_counts.data()) + layout.first_angle;
      std::vector<WeightedScanCounts> host_counts(layout.num_angles);
      const auto counts_status = cudaMemcpyAsync(host_counts.data(), counts, host_counts.size() * sizeof(WeightedScanCounts),
                                                 cudaMemcpyDeviceToHost, stream);
      const auto counts_sync = cudaStreamSynchronize(stream);
      check_error << counts_status;
      check_error << counts_sync;
      if (counts_status != cudaSuccess || counts_sync != cudaSuccess) return;

      // Cache only the weighted prefix. Fallback points are still scored from the original row.
      std::vector<LinearScanBounds> host_bounds(layout.num_angles);
      std::size_t entries = 0;
      for (int angle = 0; angle < layout.num_angles; ++angle) {
        auto& bounds = host_bounds[angle];
        bounds.cell_offset = -1;
        const int count = host_counts[angle].weighted;
        if (count <= 0 || entries + count > max_entries) continue;
        bounds.cell_offset = static_cast<int>(entries);
        entries += count;
      }
      if (entries == 0) continue;

      thrust::device_vector<uint2> cells(entries);
      thrust::device_vector<LinearScanBounds> bounds(layout.num_angles);
      auto status = cudaMemcpyAsync(thrust::raw_pointer_cast(bounds.data()), host_bounds.data(), bounds_bytes,
                                    cudaMemcpyHostToDevice, stream);
      if (status == cudaSuccess) {
        const auto linearize = small_scan ? linearize_weighted_scan<small_block_size> : linearize_weighted_scan<large_block_size>;
        linearize<<<layout.num_angles, block_size, 0, stream>>>(
          thrust::raw_pointer_cast(buffers.weighted_cells.data()) + std::size_t(layout.first_angle) * scan_capacity,
          counts,
          voxelmaps_ptr_->voxelmaps_info_[level].dense,
          thrust::raw_pointer_cast(cells.data()),
          thrust::raw_pointer_cast(bounds.data()));
        status = cudaGetLastError();
      }
      const auto sync_status = cudaStreamSynchronize(stream);
      check_error << status;
      check_error << sync_status;
      if (status != cudaSuccess || sync_status != cudaSuccess) return;

      buffers.linear_cells.swap(cells);
      buffers.linear_bounds.swap(bounds);
      buffers.linear_level = static_cast<int>(level);
      return;
    }
  } catch (const std::bad_alloc&) {
    // Preserve the weighted cache if the optional linear cache cannot be allocated.
  }
}

}  // namespace gpu
