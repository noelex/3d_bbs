#include <gpu_bbs3d/voxelmaps.cuh>
#include <gpu_bbs3d/stream_manager/check_error.cuh>

#include <cmath>
#include <limits>
#include <utility>

namespace gpu {
namespace {
constexpr float dense_min_resolution = 1.0f;
constexpr std::uint64_t dense_max_voxels = 1ull << 27;  // One bit per voxel, at most 16 MiB per level.

bool try_build_dense_grid(const VoxelMaps::Buckets& buckets, DenseVoxelGrid& grid, std::vector<std::uint32_t>& words) {
  Eigen::Vector3i min = Eigen::Vector3i::Constant(std::numeric_limits<int>::max());
  Eigen::Vector3i max = Eigen::Vector3i::Constant(std::numeric_limits<int>::lowest());
  for (const auto& bucket : buckets) {
    if (bucket.w() != 1) continue;
    min = min.cwiseMin(bucket.head<3>());
    max = max.cwiseMax(bucket.head<3>());
  }
  if ((min.array() > max.array()).any()) return false;

  const auto width = std::uint64_t(std::int64_t(max.x()) - min.x() + 1);
  const auto height = std::uint64_t(std::int64_t(max.y()) - min.y() + 1);
  const auto depth = std::uint64_t(std::int64_t(max.z()) - min.z() + 1);
  if (width > dense_max_voxels / height || width * height > dense_max_voxels / depth) return false;
  const auto word_count = (width * height * depth + 31) / 32;
  if (word_count * sizeof(std::uint32_t) >= buckets.size() * sizeof(Eigen::Vector4i)) return false;
  if (words.size() > std::numeric_limits<std::uint32_t>::max() - word_count) return false;

  const auto offset = static_cast<std::uint32_t>(words.size());
  words.resize(words.size() + word_count, 0);
  for (const auto& bucket : buckets) {
    if (bucket.w() != 1) continue;
    const auto x = std::uint64_t(std::int64_t(bucket.x()) - min.x());
    const auto y = std::uint64_t(std::int64_t(bucket.y()) - min.y());
    const auto z = std::uint64_t(std::int64_t(bucket.z()) - min.z());
    const auto index = (z * height + y) * width + x;
    words[offset + index / 32] |= std::uint32_t{1} << (index % 32);
  }
  grid = {min.x(), min.y(), min.z(), std::uint32_t(width), std::uint32_t(height), std::uint32_t(depth), offset};
  return true;
}
}  // namespace

VoxelMaps::VoxelMaps() : min_level_res_(1.0f), max_level_(6), max_bucket_scan_count_(10) {}

VoxelMaps::~VoxelMaps() {}

void VoxelMaps::create_voxelmaps(const std::vector<Eigen::Vector3f>& points, const int v_rate, cudaStream_t stream) {
  const int multi_buckets_size = max_level_ + 1;
  std::vector<Buckets> multi_buckets(multi_buckets_size);
  std::vector<DenseVoxelGrid> dense_grids(multi_buckets_size);
  std::vector<std::uint32_t> dense_words;
  std::vector<Eigen::Vector3i> coords;

  const float coarsest_resolution = std::ldexp(min_level_res_, max_level_);
  bool reuse_occupancy = v_rate == 2 && max_level_ > 0 && min_level_res_ > 0.0f && std::isfinite(coarsest_resolution);
  const float negative_normal_limit = -std::numeric_limits<float>::min() * coarsest_resolution;
  float resolution = min_level_res_;
  for (int i = 0; i < multi_buckets_size; i++) {
    UnorderedVoxelMap unordered_voxelmap;
    if (i == 0 || !reuse_occupancy) {
      coords.resize(points.size());
      std::transform(points.begin(), points.end(), coords.begin(), [&](const Eigen::Vector3f& point) {
        // Requantize each layer if a tiny negative coordinate could round to zero at a coarser resolution.
        if (reuse_occupancy && ((point.array() < 0.0f) && (point.array() > negative_normal_limit)).any()) {
          reuse_occupancy = false;
        }
        return (point.array() / resolution).floor().cast<int>();
      });
    }

    const bool build_parents = reuse_occupancy && i < max_level_;
    std::size_t parent_count = 0;
    // 0: empty, 1: voxel, -1: neighbor
    for (std::size_t j = 0; j < coords.size(); ++j) {
      const Eigen::Vector3i coord = coords[j];
      if (unordered_voxelmap.count(coord) == 0) {
        // if the coord is not in the map
        unordered_voxelmap[coord] = 1;
      } else if (unordered_voxelmap[coord] == -1) {
        // if the coord is exist as a neighbor
        unordered_voxelmap[coord] = 1;
      } else if (unordered_voxelmap[coord] == 1) {
        // if the coord is exist as a voxel
        continue;
      }

      if (build_parents) {
        // Compact the true occupied cells in first-occurrence order. Each level expands its own neighbors.
        coords[parent_count++] = coord.unaryExpr([](int x) { return x / 2 - (x % 2 < 0); });
      }
      const auto neighbor_coords = create_neighbor_coords(coord);
      for (const auto& neighbor_coord : neighbor_coords) {
        if (unordered_voxelmap.count(neighbor_coord) == 0) {
          // add neighbor coords
          unordered_voxelmap[neighbor_coord] = -1;
        }
      }
    }
    if (build_parents) coords.resize(parent_count);

    auto buckets = create_hash_buckets(unordered_voxelmap);
    // Use the same occupied cells as the hash scorer, including its neighbor cells and any insertion losses.
    if (resolution < dense_min_resolution || !try_build_dense_grid(buckets, dense_grids[i], dense_words)) {
      multi_buckets[i] = std::move(buckets);
    }

    resolution = resolution * v_rate;
  }

  // host to device
  upload_voxelmaps(multi_buckets, dense_grids, dense_words, v_rate, stream);
  // Insertion takes the first empty bucket in the lookup's probe sequence.
  stop_at_empty_bucket_ = true;
}

std::vector<Eigen::Vector3i> VoxelMaps::create_neighbor_coords(const Eigen::Vector3i& vec) {
  std::vector<Eigen::Vector3i> neighbor_coord;
  neighbor_coord.reserve(7);
  neighbor_coord.emplace_back(vec.x() - 1, vec.y() - 1, vec.z());
  neighbor_coord.emplace_back(vec.x() - 1, vec.y(), vec.z());
  neighbor_coord.emplace_back(vec.x(), vec.y() - 1, vec.z());
  neighbor_coord.emplace_back(vec.x() - 1, vec.y() - 1, vec.z() - 1);
  neighbor_coord.emplace_back(vec.x() - 1, vec.y(), vec.z() - 1);
  neighbor_coord.emplace_back(vec.x(), vec.y() - 1, vec.z() - 1);
  neighbor_coord.emplace_back(vec.x(), vec.y(), vec.z() - 1);
  return neighbor_coord;
}

VoxelMaps::Buckets VoxelMaps::create_hash_buckets(const UnorderedVoxelMap& unordered_voxelmap) {
  if (unordered_voxelmap.empty()) return {};

  // Loop until the success rate exceeds the threshold
  std::vector<Eigen::Vector4i> buckets;
  for (int num_buckets = unordered_voxelmap.size(); num_buckets <= unordered_voxelmap.size() * 16; num_buckets *= 2) {
    buckets.resize(num_buckets);
    std::fill(buckets.begin(), buckets.end(), Eigen::Vector4i::Zero());

    int success_count = 0;
    for (const auto& voxel : unordered_voxelmap) {
      Eigen::Vector4i coord;
      coord << voxel.first.x(), voxel.first.y(), voxel.first.z(), 1;
      const std::uint32_t hash = voxel_hash(coord.x(), coord.y(), coord.z());

      // Find empty bucket
      for (int i = 0; i < max_bucket_scan_count_; i++) {
        const std::uint32_t bucket_index = (hash + i) % num_buckets;

        if (buckets[bucket_index].w() == 0) {
          buckets[bucket_index] = coord;
          success_count++;
          break;
        }
      }
    }

    const double success_rate = static_cast<double>(success_count) / unordered_voxelmap.size();
    if (success_rate > 0.999) {
      break;
    }
  }

  return buckets;
}

void VoxelMaps::set_buckets_on_device(const std::vector<Buckets>& multi_buckets, const int v_rate, cudaStream_t stream) {
  upload_voxelmaps(multi_buckets, {}, {}, v_rate, stream);
  // Uploaded bucket arrays need not have been built using first-empty insertion.
  stop_at_empty_bucket_ = false;
}

void VoxelMaps::upload_voxelmaps(
  const std::vector<Buckets>& multi_buckets,
  const std::vector<DenseVoxelGrid>& dense_grids,
  const std::vector<std::uint32_t>& dense_words,
  int v_rate,
  cudaStream_t stream) {
  d_multi_buckets_.clear();
  d_multi_buckets_.resize(multi_buckets.size());
  voxelmaps_info_.resize(multi_buckets.size());

  std::vector<Eigen::Vector4i*> ptrs(multi_buckets.size(), nullptr);
  float resolution = min_level_res_;
  for (size_t i = 0; i < multi_buckets.size(); ++i) {
    const int buckets_size = multi_buckets[i].size();
    if (buckets_size > 0) {
      auto& d_buckets = d_multi_buckets_[i];
      d_buckets.resize(buckets_size);
      ptrs[i] = thrust::raw_pointer_cast(d_buckets.data());
      check_error << cudaMemcpyAsync(ptrs[i], multi_buckets[i].data(), sizeof(Eigen::Vector4i) * buckets_size, cudaMemcpyHostToDevice, stream);
    }

    VoxelMapInfo info{};
    info.res = resolution;
    info.inv_res = 1.0f / resolution;
    info.max_bucket_scan_count = buckets_size > 0 ? max_bucket_scan_count_ : 0;
    info.num_buckets = buckets_size;
    info.bucket_count_reciprocal = buckets_size > 0 ? std::numeric_limits<std::uint32_t>::max() / buckets_size : 0;
    if (!dense_grids.empty()) info.dense = dense_grids[i];
    voxelmaps_info_[i] = info;

    resolution = resolution * v_rate;
  }

  d_dense_words_ = thrust::device_vector<std::uint32_t>(dense_words.size());
  if (!dense_words.empty()) {
    check_error << cudaMemcpyAsync(
      thrust::raw_pointer_cast(d_dense_words_.data()),
      dense_words.data(),
      dense_words.size() * sizeof(dense_words[0]),
      cudaMemcpyHostToDevice,
      stream);
  }

  d_multi_buckets_ptrs_.resize(ptrs.size());
  d_voxelmaps_info_.resize(voxelmaps_info_.size());
  if (!ptrs.empty()) {
    check_error << cudaMemcpyAsync(
      thrust::raw_pointer_cast(d_multi_buckets_ptrs_.data()), ptrs.data(), sizeof(ptrs[0]) * ptrs.size(), cudaMemcpyHostToDevice, stream);
    check_error << cudaMemcpyAsync(
      thrust::raw_pointer_cast(d_voxelmaps_info_.data()),
      voxelmaps_info_.data(),
      sizeof(VoxelMapInfo) * voxelmaps_info_.size(),
      cudaMemcpyHostToDevice,
      stream);
  }

  check_error << cudaStreamSynchronize(stream);
}
}  // namespace gpu
