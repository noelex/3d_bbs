#include <cassert>
#include <tuple>
#include <type_traits>
#include <gpu_bbs3d/voxelmaps.cuh>
#include <gpu_bbs3d/bbs3d.cuh>
#include <gpu_bbs3d/stream_manager/check_error.cuh>
#include <discrete_transformation/discrete_transformation.hpp>

namespace gpu {
namespace {

// BBS scores are integer hit counts, bounded by the number of scan points.
class ScoreBuckets {
public:
  using Candidate = DiscreteTransformation<float>;

  explicit ScoreBuckets(std::size_t scan_size) : buckets_(scan_size + 1) {}

  bool empty() const { return count_ == 0; }

  void push(const Candidate& candidate) {
    const auto score = candidate.score;
    assert(score >= 0 && static_cast<std::size_t>(score) < buckets_.size());
    buckets_[score].push_back(candidate);
    highest_ = std::max(highest_, score);
    ++count_;
  }

  const Candidate& top() const { return buckets_[highest_].back(); }

  void pop() {
    buckets_[highest_].pop_back();
    if (--count_ == 0) {
      highest_ = -1;
    } else {
      while (buckets_[highest_].empty()) --highest_;
    }
  }

private:
  std::vector<std::vector<Candidate>> buckets_;
  std::size_t count_ = 0;
  int highest_ = -1;
};

}  // namespace

BBS3D::BBS3D()
: v_rate_(2.0f),
  branch_copy_size_(10000),
  score_threshold_percentage_(0.0),
  use_timeout_(false),
  timeout_duration_(10000),
  has_timed_out_(false),
  has_localized_(false),
  voxelmaps_folder_name_("voxelmaps_coords") {
  check_error << cudaStreamCreate(&stream);

  inv_v_rate_ = 1.0f / v_rate_;
  min_rpy_ << -0.02f, -0.02f, 0.0f;
  max_rpy_ << 0.02f, 0.02f, 2 * M_PI;
}

BBS3D::~BBS3D() {
  check_error << cudaStreamDestroy(stream);
}

void BBS3D::set_timeout_duration_in_msec(const int msec) {
  timeout_duration_ = std::chrono::milliseconds(msec);
}

void BBS3D::set_tar_points(const std::vector<Eigen::Vector3f>& points, float min_level_res, int max_level) {
  voxelmaps_ptr_.reset(new VoxelMaps);
  voxelmaps_ptr_->set_min_res(min_level_res);
  voxelmaps_ptr_->set_max_level(max_level);
  voxelmaps_ptr_->create_voxelmaps(points, v_rate_, stream);
}

void BBS3D::set_src_points(const std::vector<Eigen::Vector3f>& points) {
  int src_size = points.size();
  src_points_.clear();
  src_points_.shrink_to_fit();
  src_points_.resize(src_size);
  std::copy(points.begin(), points.end(), src_points_.begin());

  d_src_points_.clear();
  d_src_points_.shrink_to_fit();
  d_src_points_.resize(src_size);
  check_error << cudaMemcpyAsync(
    thrust::raw_pointer_cast(d_src_points_.data()),
    points.data(),
    sizeof(Eigen::Vector3f) * src_size,
    cudaMemcpyHostToDevice,
    stream);
}

void BBS3D::set_trans_search_range(const std::vector<Eigen::Vector3f>& points) {
  // The minimum and maximum x, y, z values are selected from the 3D coordinate vector.
  Eigen::Vector3f min_xyz = Eigen::Vector3f::Constant(std::numeric_limits<float>::max());
  Eigen::Vector3f max_xyz = Eigen::Vector3f::Constant(std::numeric_limits<float>::lowest());

  for (const auto& point : points) {
    min_xyz = min_xyz.cwiseMin(point);
    max_xyz = max_xyz.cwiseMax(point);
  }

  set_trans_search_range(min_xyz, max_xyz);
}

void BBS3D::set_trans_search_range(const Eigen::Vector3f& min_xyz, const Eigen::Vector3f& max_xyz) {
  min_xyz_ = min_xyz;
  max_xyz_ = max_xyz;
  const int max_level = voxelmaps_ptr_->get_max_level();
  const float top_res = voxelmaps_ptr_->voxelmaps_info_[max_level].res;
  init_tx_range_ = std::make_pair<int, int>(std::floor(min_xyz.x() / top_res), std::ceil(max_xyz.x() / top_res));
  init_ty_range_ = std::make_pair<int, int>(std::floor(min_xyz.y() / top_res), std::ceil(max_xyz.y() / top_res));
  init_tz_range_ = std::make_pair<int, int>(std::floor(min_xyz.z() / top_res), std::ceil(max_xyz.z() / top_res));
}

void BBS3D::calc_angular_info(std::vector<AngularInfo>& ang_info_vec) {
  float max_norm = src_points_[0].norm();
  for (const auto& point : src_points_) {
    float norm = point.norm();
    if (norm > max_norm) {
      max_norm = norm;
    }
  }

  const int max_level = voxelmaps_ptr_->get_max_level();
  for (int i = max_level; i >= 0; i--) {
    const float cosine = 1 - (std::pow(voxelmaps_ptr_->voxelmaps_info_[i].res, 2) / std::pow(max_norm, 2)) * 0.5f;
    float ori_res = std::acos(max(cosine, -1.0f));
    ori_res = std::floor(ori_res * 10000) / 10000;
    Eigen::Vector3f rpy_res_temp;
    rpy_res_temp.x() = ori_res <= std::abs(max_rpy_.x() - min_rpy_.x()) ? ori_res : 0.0f;
    rpy_res_temp.y() = ori_res <= std::abs(max_rpy_.y() - min_rpy_.y()) ? ori_res : 0.0f;
    rpy_res_temp.z() = ori_res <= std::abs(max_rpy_.z() - min_rpy_.z()) ? ori_res : 0.0f;

    Eigen::Vector3f max_rpy_piece;
    if (i == max_level) {
      max_rpy_piece = max_rpy_ - min_rpy_;
    } else {
      max_rpy_piece.x() = ang_info_vec[i + 1].rpy_res.x() != 0.0f ? ang_info_vec[i + 1].rpy_res.x() : max_rpy_.x() - min_rpy_.x();
      max_rpy_piece.y() = ang_info_vec[i + 1].rpy_res.y() != 0.0f ? ang_info_vec[i + 1].rpy_res.y() : max_rpy_.y() - min_rpy_.y();
      max_rpy_piece.z() = ang_info_vec[i + 1].rpy_res.z() != 0.0f ? ang_info_vec[i + 1].rpy_res.z() : max_rpy_.z() - min_rpy_.z();
    }

    // Angle division number
    Eigen::Vector3i num_division;
    num_division.x() = rpy_res_temp.x() == 0.0f ? 1 : std::ceil(max_rpy_piece.x() / rpy_res_temp.x());
    num_division.y() = rpy_res_temp.y() == 0.0f ? 1 : std::ceil(max_rpy_piece.y() / rpy_res_temp.y());
    num_division.z() = rpy_res_temp.z() == 0.0f ? 1 : std::ceil(max_rpy_piece.z() / rpy_res_temp.z());
    ang_info_vec[i].num_division = num_division;

    // Bisect an angle
    ang_info_vec[i].rpy_res.x() = num_division.x() == 1 ? 0.0f : max_rpy_piece.x() / num_division.x();
    ang_info_vec[i].rpy_res.y() = num_division.y() == 1 ? 0.0f : max_rpy_piece.y() / num_division.y();
    ang_info_vec[i].rpy_res.z() = num_division.z() == 1 ? 0.0f : max_rpy_piece.z() / num_division.z();

    ang_info_vec[i].min_rpy.x() = ang_info_vec[i].rpy_res.x() == 0.0f ? 0.0f : min_rpy_.x();
    ang_info_vec[i].min_rpy.y() = ang_info_vec[i].rpy_res.y() == 0.0f ? 0.0f : min_rpy_.y();
    ang_info_vec[i].min_rpy.z() = ang_info_vec[i].rpy_res.z() == 0.0f ? 0.0f : min_rpy_.z();
  }
}

std::vector<DiscreteTransformation<float>> BBS3D::create_init_transset(const AngularInfo& init_ang_info) {
  const int init_transset_size = (init_tx_range_.second - init_tx_range_.first + 1) * (init_ty_range_.second - init_ty_range_.first + 1) *
                                 (init_tz_range_.second - init_tz_range_.first + 1) * (init_ang_info.num_division.x()) *
                                 (init_ang_info.num_division.y()) * (init_ang_info.num_division.z());

  const int max_level = voxelmaps_ptr_->get_max_level();

  std::vector<DiscreteTransformation<float>> transset;
  transset.reserve(init_transset_size);
  for (int tx = init_tx_range_.first; tx <= init_tx_range_.second; tx++) {
    for (int ty = init_ty_range_.first; ty <= init_ty_range_.second; ty++) {
      for (int tz = init_tz_range_.first; tz <= init_tz_range_.second; tz++) {
        for (int roll = 0; roll < init_ang_info.num_division.x(); roll++) {
          for (int pitch = 0; pitch < init_ang_info.num_division.y(); pitch++) {
            for (int yaw = 0; yaw < init_ang_info.num_division.z(); yaw++) {
              transset.emplace_back(DiscreteTransformation<float>(0, max_level, tx, ty, tz, roll, pitch, yaw));
            }
          }
        }
      }
    }
  }
  return transset;
}

void BBS3D::localize() {
  localize({});
}

void BBS3D::localize(const CandidateFilterFactory& make_filter) {
  localize(make_filter, {});
}

void BBS3D::localize(const CandidateFilterFactory& make_filter, const TiedPoseSelector& select_tied_pose) {
  // The selector handles ties independently of traversal order. Preserve the heap's tie behavior for the other callers.
  if (select_tied_pose) {
    localize_with_queue<true>(make_filter, select_tied_pose);
  } else {
    localize_with_queue<false>(make_filter, select_tied_pose);
  }
}

template <bool UseBuckets>
void BBS3D::localize_with_queue(const CandidateFilterFactory& make_filter, const TiedPoseSelector& select_tied_pose) {
  using Clock = std::chrono::steady_clock;
  const auto start_time = Clock::now();
  const auto time_limit = start_time + timeout_duration_;
  const auto update_timing = [&] {
    const auto end_time = Clock::now();
    elapsed_time_ = std::chrono::duration<double, std::milli>(end_time - start_time).count();
    has_timed_out_ = use_timeout_ && end_time >= time_limit;
  };
  has_timed_out_ = false;
  has_localized_ = false;
  best_score_ = 0;
  if (use_timeout_ && timeout_duration_.count() <= 0) {
    has_timed_out_ = true;
    elapsed_time_ = 0;
    return;
  }

  const int score_threshold = std::floor(src_points_.size() * score_threshold_percentage_);
  int best_score = score_threshold;
  DiscreteTransformation<float> best_trans(best_score);
  std::vector<DiscreteTransformation<float>> tied_leaves;

  const int max_level = voxelmaps_ptr_->get_max_level();
  std::vector<AngularInfo> ang_info_vec(max_level + 1);
  calc_angular_info(ang_info_vec);
  const auto keep = make_filter ? make_filter(ang_info_vec, voxelmaps_ptr_->get_min_res(), static_cast<int>(v_rate_)) : CandidateFilter{};
  const auto prune = [&](std::vector<DiscreteTransformation<float>>& candidates, std::size_t from) {
    if (!keep) return;
    candidates.erase(
      std::remove_if(candidates.begin() + from, candidates.end(), [&](const auto& candidate) { return !keep(candidate); }),
      candidates.end());
  };
  thrust::device_vector<AngularInfo> d_ang_info_vec(ang_info_vec.size());
  const auto angle_upload_status = cudaMemcpyAsync(
    thrust::raw_pointer_cast(d_ang_info_vec.data()),
    ang_info_vec.data(),
    sizeof(AngularInfo) * ang_info_vec.size(),
    cudaMemcpyHostToDevice,
    stream);
  if (angle_upload_status != cudaSuccess) {
    check_error << angle_upload_status;
    update_timing();
    return;
  }

  ScoreBuffers score_buffers;
  using Queue = std::conditional_t<UseBuckets, ScoreBuckets, std::priority_queue<DiscreteTransformation<float>>>;
  auto trans_queue = [&] {
    if constexpr (UseBuckets) return Queue(src_points_.size());
    else return Queue{};
  }();
  {
    auto roots = create_init_transset(ang_info_vec[max_level]);
    prune(roots, 0);
    if (!roots.empty() && (!use_timeout_ || Clock::now() < time_limit)) {
      prepare_weighted_scan(ang_info_vec, d_ang_info_vec, score_buffers);
      if (!use_timeout_ || Clock::now() < time_limit) {
        // Score every root exactly before loading the queue.
        const CandidateRange range{roots.data(), roots.size(), 0};
        if (!calc_scores(&range, 1, roots.size(), d_ang_info_vec, 0, score_buffers)) {
          update_timing();
          return;
        }
        for (std::size_t i = 0; i < roots.size(); ++i) {
          roots[i].score = score_buffers.host_scores[i];
        }
        if constexpr (UseBuckets) {
          for (const auto& root : roots) trans_queue.push(root);
        } else {
          trans_queue = Queue(roots.begin(), roots.end());
        }
      }
    }
  }

  struct GeneratedRange {
    int level;
    std::size_t begin;
    std::size_t end;
  };
  // The roots have already been scored. Later candidates occupy levels below max_level.
  std::vector<std::vector<DiscreteTransformation<float>>> pending_by_level(max_level);
  std::vector<CandidateRange> level_ranges(max_level);
  std::vector<GeneratedRange> generation_order;
  std::size_t pending_count = 0;
  const auto score_pending = [&] {
    std::size_t offset = 0;
    for (std::size_t level = 0; level < pending_by_level.size(); ++level) {
      const auto& candidates = pending_by_level[level];
      level_ranges[level] = {candidates.data(), candidates.size(), offset};
      offset += candidates.size();
    }
    if (!calc_scores(level_ranges.data(), level_ranges.size(), pending_count, d_ang_info_vec, best_score, score_buffers)) {
      update_timing();
      return false;
    }
    // Read the level-ordered scores in generation order when adding candidates to the queue.
    for (const auto& range : generation_order) {
      auto& candidates = pending_by_level[range.level];
      const auto* scores = score_buffers.host_scores.data() + level_ranges[range.level].offset;
      for (std::size_t i = range.begin; i < range.end; ++i) {
        const int score = scores[i];
        if (score >= best_score) {
          candidates[i].score = score;
          trans_queue.push(candidates[i]);
        }
      }
    }
    for (auto& candidates : pending_by_level) candidates.clear();
    generation_order.clear();
    pending_count = 0;
    return true;
  };
  while (!trans_queue.empty() || pending_count != 0) {
    if (use_timeout_ && Clock::now() >= time_limit) break;

    // The last expanded candidate can leave a partial batch to score.
    if (trans_queue.empty()) {
      if (!score_pending()) return;
      continue;
    }

    auto trans = trans_queue.top();
    trans_queue.pop();

    // Score the pending batch when the popped candidate empties the queue.
    if (trans_queue.empty() && pending_count != 0) {
      if (!score_pending()) return;
    }

    // pruning
    if (trans.score < best_score) {
      continue;
    }
    if (trans.is_leaf()) {
      if (select_tied_pose && trans.score > score_threshold) {
        if (trans.score > best_score) tied_leaves.clear();
        tied_leaves.push_back(trans);
      }
      best_trans = trans;
      best_score = trans.score;
    } else {
      const int child_level = trans.level - 1;
      auto& candidates = pending_by_level[child_level];
      const auto from = candidates.size();
      trans.branch(candidates, child_level, static_cast<int>(v_rate_), ang_info_vec[child_level].num_division);
      prune(candidates, from);
      const auto end = candidates.size();
      pending_count += end - from;
      if (end != from) {
        if (!generation_order.empty() && generation_order.back().level == child_level) {
          generation_order.back().end = end;
        } else {
          generation_order.push_back({child_level, from, end});
        }
      }
    }

    if (pending_count != 0 && pending_count >= static_cast<std::size_t>(branch_copy_size_)) {
      if (!score_pending()) return;
    }
  }

  const auto deadline = use_timeout_ ? time_limit : Clock::time_point::max();
  if (best_score > score_threshold && (!use_timeout_ || Clock::now() < deadline)) {
    const float min_res = voxelmaps_ptr_->get_min_res();
    const auto& angles = ang_info_vec[0];
    if (tied_leaves.size() > 1) {
      const auto key = [](const auto& t) { return std::tie(t.x, t.y, t.z, t.roll, t.pitch, t.yaw); };
      std::sort(tied_leaves.begin(), tied_leaves.end(), [&](const auto& a, const auto& b) { return key(a) < key(b); });
      std::vector<Eigen::Matrix4f> poses;
      poses.reserve(tied_leaves.size());
      for (auto& leaf : tied_leaves) {
        if (use_timeout_ && Clock::now() >= deadline) break;
        poses.push_back(leaf.create_matrix(min_res, angles.rpy_res, angles.min_rpy));
      }
      if (poses.size() == tied_leaves.size()) {
        const auto selected = select_tied_pose(poses, src_points_, deadline);
        global_pose_ = poses[selected < poses.size() ? selected : 0];
      }
    } else {
      global_pose_ = best_trans.create_matrix(min_res, angles.rpy_res, angles.min_rpy);
    }
  }

  update_timing();
  if (best_score > score_threshold && !has_timed_out_) {
    best_score_ = best_score;
    has_localized_ = true;
  }
}
}  // namespace gpu
