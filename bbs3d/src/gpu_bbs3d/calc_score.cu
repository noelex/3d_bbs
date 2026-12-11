#include <cfloat>
#include <cmath>
#include <new>
#include <cub/block/block_radix_sort.cuh>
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

__device__ __forceinline__ bool dense_hit(const DenseVoxelGrid& grid, const std::uint32_t* words, int x, int y, int z) {
  // Unsigned offsets let the extent checks reject coordinates below the grid origin.
  const auto dx = std::uint32_t(x) - std::uint32_t(grid.min_x);
  const auto dy = std::uint32_t(y) - std::uint32_t(grid.min_y);
  const auto dz = std::uint32_t(z) - std::uint32_t(grid.min_z);
  if (dx >= grid.width || dy >= grid.height || dz >= grid.depth) return false;
  const auto index = (dz * grid.height + dy) * grid.width + dx;
  return (words[grid.word_offset + index / 32] >> (index % 32)) & 1u;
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
  int* counts) {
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
    // The factor covers both dot-product evaluations, including different FMA grouping, and the translation addition.
    const float guard = 16 * FLT_EPSILON * (max_translation + point.cwiseAbs().sum() * inv_resolution + 1.0f);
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
  if (threadIdx.x == 0) counts[angle] = total;
  auto* row = cells + angle * scan_capacity;
  for (int i = 0; i < points_per_thread; ++i) {
    if (!weights[i]) continue;
    const unsigned key = keys[i];
    row[offset++] = (key & fallback_flag) ? make_uint2(key & ~fallback_flag, 0) : make_uint2(key, weights[i]);
  }
}
}  // namespace

template <bool PruneBelowMinimum, bool StopAtEmptyBucket, bool EnableDense, int ScanCapacity = 0>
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
  const int* weighted_counts) {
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
    const int count = weighted_counts[angle];
    int score = 0;
    int misses = 0;
    int queried = 0;
    for (; queried < count; ++queried) {
      const uint2 cell = cells[queried];
      if (cell.y == 0) break;
      const int x = decode_coord(cell.x) + trans.x;
      const int y = decode_coord(cell.x >> coord_bits) + trans.y;
      const int z = decode_coord(cell.x >> (2 * coord_bits)) + trans.z;
      if (dense_hit(dense, dense_words, x, y, z)) {
        score += cell.y;
      } else {
        misses += cell.y;
        if (PruneBelowMinimum && misses > max_misses) {
          scores[pose_index] = -1;
          return;
        }
      }
    }
    if (queried < count) {
      const Eigen::Matrix3f rotation = scoring_rotation(ang_info, trans.roll, trans.pitch, trans.yaw);
      for (; queried < count; ++queried) {
        const auto& point = thrust::raw_pointer_cast(points_ptr)[cells[queried].x];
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

bool BBS3D::calc_scores(
  const CandidateRange* ranges,
  std::size_t range_count,
  std::size_t candidate_count,
  thrust::device_vector<AngularInfo>& d_ang_info_vec,
  int minimum_score,
  ScoreBuffers& buffers) {
  if (buffers.candidates.size() < candidate_count) {
    buffers.candidates.resize(candidate_count);
    buffers.scores.resize(candidate_count);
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
    if (src_points_.size() <= small_scan_capacity) {
      score_kernel = minimum_score > 0
        ? calc_scores_kernel<true, true, true, small_scan_capacity>
        : calc_scores_kernel<false, true, true, small_scan_capacity>;
    } else {
      score_kernel = minimum_score > 0
        ? calc_scores_kernel<true, true, true, large_scan_capacity>
        : calc_scores_kernel<false, true, true, large_scan_capacity>;
    }
  }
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
    thrust::raw_pointer_cast(buffers.weighted_counts.data()));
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
    thrust::device_vector<int> counts(num_angles);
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
  }
}

}  // namespace gpu
