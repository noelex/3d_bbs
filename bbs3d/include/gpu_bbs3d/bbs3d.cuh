#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <queue>
#include <chrono>
#include <vector>
#include <Eigen/Dense>

#include <discrete_transformation/discrete_transformation.hpp>

// thrust
#include <cuda_runtime.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

namespace gpu {
class VoxelMaps;

struct AngularInfo {
  Eigen::Vector3i num_division;
  Eigen::Vector3f rpy_res;
  Eigen::Vector3f min_rpy;
};

struct WeightedScanLevel {
  int first_angle = -1;
  int pitches = 0;
  int yaws = 0;
  int num_angles = 0;
  float max_translation = 0.0f;
};

struct WeightedScanCounts {
  int total;
  int weighted;
};

struct LinearScanBounds {
  int min_x, min_y, min_z;
  std::uint32_t valid_x, valid_y, valid_z;
  int cell_offset;
};

class BBS3D {
public:
  using CandidateFilter = std::function<bool(const DiscreteTransformation<float>&)>;
  // Build the filter once per search from the angular lattice, minimum voxel resolution, and expansion rate.
  using CandidateFilterFactory = std::function<CandidateFilter(const std::vector<AngularInfo>&, float, int)>;
  // Select an index from the highest-score poses, presented in a fixed order.
  using TiedPoseSelector =
    std::function<size_t(const std::vector<Eigen::Matrix4f>&, const std::vector<Eigen::Vector3f>&, std::chrono::steady_clock::time_point)>;

  BBS3D();
  ~BBS3D();

  void set_tar_points(const std::vector<Eigen::Vector3f>& points, float min_level_res, int max_level);

  void set_src_points(const std::vector<Eigen::Vector3f>& points);

  void set_trans_search_range(const std::vector<Eigen::Vector3f>& points);

  void set_trans_search_range(const Eigen::Vector3f& min_xyz, const Eigen::Vector3f& max_xyz);

  void set_angular_search_range(const Eigen::Vector3f& min_rpy, const Eigen::Vector3f& max_rpy) {
    min_rpy_ = min_rpy;
    max_rpy_ = max_rpy;
  }

  void set_voxel_expantion_rate(const float rate) {
    v_rate_ = rate;
    inv_v_rate_ = 1.0f / rate;
  }

  void set_branch_copy_size(int size) { branch_copy_size_ = size; }

  void set_score_threshold_percentage(float percentage) { score_threshold_percentage_ = percentage; }

  void enable_timeout() { use_timeout_ = true; }

  void disable_timeout() { use_timeout_ = false; }

  void set_timeout_duration_in_msec(const int msec);

  std::vector<Eigen::Vector3f> get_src_points() const { return src_points_; }

  bool set_voxelmaps_coords(const std::string& folder_path);

  std::pair<Eigen::Vector3f, Eigen::Vector3f> get_trans_search_range() const {
    return std::pair<Eigen::Vector3f, Eigen::Vector3f>{min_xyz_, max_xyz_};
  }

  std::vector<Eigen::Vector3f> get_angular_search_range() const { return std::vector<Eigen::Vector3f>{min_rpy_, max_rpy_}; }

  Eigen::Matrix4f get_global_pose() const { return global_pose_; }

  int get_best_score() const { return best_score_; }

  double get_elapsed_time() const { return elapsed_time_; }

  float get_best_score_percentage() {
    if (src_points_.size() == 0)
      return 0.0f;
    else
      return static_cast<float>(best_score_) / src_points_.size();
  };

  bool has_timed_out() { return has_timed_out_; }

  bool has_localized() { return has_localized_; }

  void localize();
  void localize(const CandidateFilterFactory& make_filter);
  void localize(const CandidateFilterFactory& make_filter, const TiedPoseSelector& select_tied_pose);

private:
  template <bool UseBuckets>
  void localize_with_queue(const CandidateFilterFactory& make_filter, const TiedPoseSelector& select_tied_pose);

  struct CandidateRange {
    const DiscreteTransformation<float>* data;
    std::size_t size;
    std::size_t offset;
  };

  struct ScoreBuffers {
    thrust::device_vector<DiscreteTransformation<float>> candidates;
    thrust::device_vector<int> scores;
    std::vector<int> host_scores;
    thrust::device_vector<WeightedScanLevel> weighted_levels;
    thrust::device_vector<uint2> weighted_cells;
    thrust::device_vector<WeightedScanCounts> weighted_counts;
    int linear_level = -1;
    thrust::device_vector<uint2> linear_cells;
    thrust::device_vector<LinearScanBounds> linear_bounds;
  };

  void prepare_weighted_scan(
    const std::vector<AngularInfo>& angular_info,
    const thrust::device_vector<AngularInfo>& device_angles,
    ScoreBuffers& buffers);

  void prepare_linear_scan(const std::vector<WeightedScanLevel>& levels, ScoreBuffers& buffers);

  void calc_angular_info(std::vector<AngularInfo>& ang_info_vec);

  std::vector<DiscreteTransformation<float>> create_init_transset(const AngularInfo& init_ang_info);

  bool calc_scores(
    const CandidateRange* ranges,
    std::size_t range_count,
    std::size_t candidate_count,
    thrust::device_vector<AngularInfo>& d_ang_info_vec,
    int minimum_score,
    ScoreBuffers& buffers);

  // pcd iof
  bool load_voxel_params(const std::string& voxelmaps_folder_path);

  std::vector<std::vector<Eigen::Vector4i>> set_multi_buckets(const std::string& voxelmaps_folder_path);

private:
  Eigen::Matrix4f global_pose_;
  bool has_timed_out_, has_localized_;
  double elapsed_time_;

  cudaStream_t stream;

  std::vector<Eigen::Vector3f> src_points_;

  thrust::device_vector<Eigen::Vector3f> d_src_points_;

  std::unique_ptr<VoxelMaps> voxelmaps_ptr_;
  std::string voxelmaps_folder_name_;

  float v_rate_;  // voxel expansion rate
  float inv_v_rate_;

  int branch_copy_size_, best_score_;
  double score_threshold_percentage_;
  bool use_timeout_;
  std::chrono::milliseconds timeout_duration_;
  Eigen::Vector3f min_xyz_;
  Eigen::Vector3f max_xyz_;
  Eigen::Vector3f min_rpy_;
  Eigen::Vector3f max_rpy_;
  std::pair<int, int> init_tx_range_;
  std::pair<int, int> init_ty_range_;
  std::pair<int, int> init_tz_range_;
};
}  // namespace gpu
