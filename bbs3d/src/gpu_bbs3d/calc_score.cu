#include <gpu_bbs3d/bbs3d.cuh>
#include <gpu_bbs3d/voxelmaps.cuh>
#include <gpu_bbs3d/stream_manager/check_error.cuh>
#include <discrete_transformation/discrete_transformation.hpp>

namespace gpu {
template <bool PruneBelowMinimum, bool StopAtEmptyBucket>
__global__ void calc_scores_kernel(
  const thrust::device_ptr<Eigen::Vector4i*> multi_buckets_ptrs,
  const thrust::device_ptr<VoxelMapInfo> voxelmap_info_ptr,
  const thrust::device_ptr<AngularInfo> d_ang_info_vec_ptr,
  thrust::device_ptr<DiscreteTransformation<float>> trans_ptr,
  size_t index_size,
  const thrust::device_ptr<Eigen::Vector3f> points_ptr,
  size_t num_points,
  int max_misses) {
  const size_t pose_index = threadIdx.x + blockIdx.x * blockDim.x;
  if (pose_index > index_size) {
    return;
  }

  DiscreteTransformation<float>& trans = *thrust::raw_pointer_cast(trans_ptr + pose_index);
  const VoxelMapInfo& voxelmap_info = *thrust::raw_pointer_cast(voxelmap_info_ptr + trans.level);
  const AngularInfo& ang_info = *thrust::raw_pointer_cast(d_ang_info_vec_ptr + trans.level);
  const Eigen::Vector4i* buckets = thrust::raw_pointer_cast(multi_buckets_ptrs)[trans.level];
  const std::uint32_t num_buckets = voxelmap_info.num_buckets;
  const std::uint32_t bucket_count_reciprocal = voxelmap_info.bucket_count_reciprocal;

  const Eigen::Vector3f translation(trans.x * voxelmap_info.res, trans.y * voxelmap_info.res, trans.z * voxelmap_info.res);
  const Eigen::AngleAxisf yaw(trans.yaw * ang_info.rpy_res.z() + ang_info.min_rpy.z(), Eigen::Vector3f::UnitZ());
  const Eigen::AngleAxisf pitch(trans.pitch * ang_info.rpy_res.y() + ang_info.min_rpy.y(), Eigen::Vector3f::UnitY());
  const Eigen::AngleAxisf roll(trans.roll * ang_info.rpy_res.x() + ang_info.min_rpy.x(), Eigen::Vector3f::UnitX());
  const Eigen::Matrix3f rotation = (yaw * pitch * roll).toRotationMatrix();

  int score = 0;
  for (size_t i = 0; i < num_points; i++) {
    const Eigen::Vector3f& point = thrust::raw_pointer_cast(points_ptr)[i];
    const Eigen::Vector3f transed_point = rotation * point + translation;

    // coord to hash
    const Eigen::Vector3i coord = (transed_point.array() * voxelmap_info.inv_res).floor().cast<int>();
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

    if (PruneBelowMinimum && static_cast<int>(i + 1) - score > max_misses) {
      // Even hitting every remaining point would leave the score below the CPU cutoff.
      trans.score = -1;
      return;
    }
  }
  trans.score = score;
}

std::vector<DiscreteTransformation<float>> BBS3D::calc_scores(
  const std::vector<DiscreteTransformation<float>>& h_transset,
  thrust::device_vector<AngularInfo>& d_ang_info_vec,
  int minimum_score) {
  size_t transset_size = h_transset.size();
  thrust::device_vector<DiscreteTransformation<float>> d_transset(transset_size);
  check_error << cudaMemcpyAsync(
    thrust::raw_pointer_cast(d_transset.data()),
    h_transset.data(),
    sizeof(DiscreteTransformation<float>) * transset_size,
    cudaMemcpyHostToDevice,
    stream);

  const size_t block_size = 32;
  const size_t num_blocks = (transset_size + (block_size - 1)) / block_size;

  const int max_misses = static_cast<int>(src_points_.size()) - std::max(0, minimum_score);
  const bool stop_at_empty_bucket = voxelmaps_ptr_->can_stop_at_empty_bucket();
  const auto score_kernel = minimum_score > 0
    ? (stop_at_empty_bucket ? calc_scores_kernel<true, true> : calc_scores_kernel<true, false>)
    : (stop_at_empty_bucket ? calc_scores_kernel<false, true> : calc_scores_kernel<false, false>);
  score_kernel<<<num_blocks, block_size, 0, stream>>>(
    voxelmaps_ptr_->d_multi_buckets_ptrs_.data(),
    voxelmaps_ptr_->d_voxelmaps_info_.data(),
    d_ang_info_vec.data(),
    d_transset.data(),
    transset_size - 1,
    d_src_points_.data(),
    src_points_.size(),
    max_misses);

  std::vector<DiscreteTransformation<float>> h_output(transset_size);
  check_error << cudaMemcpyAsync(
    h_output.data(),
    thrust::raw_pointer_cast(d_transset.data()),
    sizeof(DiscreteTransformation<float>) * transset_size,
    cudaMemcpyDeviceToHost,
    stream);

  check_error << cudaStreamSynchronize(stream);
  return h_output;
}
}  // namespace gpu
