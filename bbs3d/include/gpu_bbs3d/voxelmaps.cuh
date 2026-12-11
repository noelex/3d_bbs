#pragma once

#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <Eigen/Dense>
#include <boost/functional/hash/hash.hpp>

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

namespace gpu {
struct DenseVoxelGrid {
  int min_x, min_y, min_z;
  std::uint32_t width, height, depth;
  std::uint32_t word_offset;
};

struct VoxelMapInfo {
  int num_buckets;
  int max_bucket_scan_count;
  std::uint32_t bucket_count_reciprocal;
  float res;
  float inv_res;
  DenseVoxelGrid dense;
};

__host__ __device__ inline std::uint32_t voxel_hash(int x, int y, int z) {
  return (static_cast<std::uint32_t>(x) * 73856093u) ^ (static_cast<std::uint32_t>(y) * 19349669u) ^
         (static_cast<std::uint32_t>(z) * 83492791u);
}

class VoxelMaps {
public:
  VoxelMaps();
  ~VoxelMaps();

  struct VectorHash {
    size_t operator()(const Eigen::Vector3i& x) const {
      size_t seed = 0;
      boost::hash_combine(seed, x[0]);
      boost::hash_combine(seed, x[1]);
      boost::hash_combine(seed, x[2]);
      return seed;
    }
  };

  struct VctorEqual {
    bool operator()(const Eigen::Vector3i& v1, const Eigen::Vector3i& v2) const { return v1 == v2; }
  };

  using UnorderedVoxelMap = std::unordered_map<Eigen::Vector3i, int, VectorHash, VctorEqual>;
  using Buckets = std::vector<Eigen::Vector4i>;
  using DeviceBuckets = thrust::device_vector<Eigen::Vector4i>;

  void set_min_res(float min_level_res) { min_level_res_ = min_level_res; }

  void set_max_level(int max_level) { max_level_ = max_level; }

  void set_max_bucket_scan_count(int max_bucket_scan_count) { max_bucket_scan_count_ = max_bucket_scan_count; }

  float get_min_res() const { return min_level_res_; }

  int get_max_level() const { return max_level_; }

  int get_max_bucket_scan_count() const { return max_bucket_scan_count_; }

  bool can_stop_at_empty_bucket() const { return stop_at_empty_bucket_; }
  bool has_dense_levels() const { return !d_dense_words_.empty(); }

  void create_voxelmaps(const std::vector<Eigen::Vector3f>& points, const int v_rate, cudaStream_t stream);

  void set_buckets_on_device(const std::vector<Buckets>& multi_buckets, const int v_rate, cudaStream_t stream);

private:
  std::vector<Eigen::Vector3i> create_neighbor_coords(const Eigen::Vector3i& vec);

  Buckets create_hash_buckets(const UnorderedVoxelMap& unordered_voxelmap);
  void upload_voxelmaps(
    const std::vector<Buckets>& multi_buckets,
    const std::vector<DenseVoxelGrid>& dense_grids,
    const std::vector<std::uint32_t>& dense_words,
    int v_rate,
    cudaStream_t stream);

public:
  std::vector<DeviceBuckets> d_multi_buckets_;
  thrust::device_vector<Eigen::Vector4i*> d_multi_buckets_ptrs_;

  std::vector<VoxelMapInfo> voxelmaps_info_;
  thrust::device_vector<VoxelMapInfo> d_voxelmaps_info_;
  thrust::device_vector<std::uint32_t> d_dense_words_;

private:
  float min_level_res_;
  int max_level_, max_bucket_scan_count_;
  bool stop_at_empty_bucket_ = false;
};
}  // namespace gpu
