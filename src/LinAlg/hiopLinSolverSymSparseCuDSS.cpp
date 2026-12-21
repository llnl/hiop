#include "hiopLinSolverSymSparseCuDSS.hpp"

#ifdef HIOP_USE_CUDSS

#include "hiopMatrixSparse.hpp"
#include "hiopVector.hpp"

#include <algorithm>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace hiop
{
namespace
{

__global__ void gather_csr_values(double* csr_values,
                                  const double* triplet_values,
                                  const int* source_offsets,
                                  const int* sources,
                                  int csr_nnz)
{
  const int entry = blockIdx.x * blockDim.x + threadIdx.x;
  if(entry < csr_nnz) {
    double value = 0.0;
    for(int position = source_offsets[entry]; position < source_offsets[entry + 1]; ++position) {
      value += triplet_values[sources[position]];
    }
    csr_values[entry] = value;
  }
}

}  // namespace

hiopLinSolverSymSparseCuDSS::hiopLinSolverSymSparseCuDSS(const int& n,
                                                         const int& nnz,
                                                         hiopNlpFormulation* nlp)
    : hiopLinSolverSymSparse(n, nnz, nlp),
      n_(n),
      input_nnz_(nnz),
      csr_nnz_(0),
      initialized_(false),
      setup_complete_(false),
      factorization_complete_(false),
      input_on_device_(false),
      stream_(nullptr),
      handle_(nullptr),
      config_(nullptr),
      data_(nullptr),
      matrix_(nullptr),
      rhs_(nullptr),
      solution_(nullptr),
      csr_offsets_device_(nullptr),
      csr_columns_device_(nullptr),
      value_source_offsets_device_(nullptr),
      value_sources_device_(nullptr),
      csr_values_device_(nullptr),
      rhs_device_(nullptr),
      solution_device_(nullptr)
{
  const std::string mem_space = nlp_->options->GetString("mem_space");
  input_on_device_ = mem_space == "device" || mem_space == "um";
  initialized_ = initialize();
}

hiopLinSolverSymSparseCuDSS::~hiopLinSolverSymSparseCuDSS()
{
  destroy_cudss_objects();
  cudaFree(solution_device_);
  cudaFree(rhs_device_);
  cudaFree(csr_values_device_);
  cudaFree(value_sources_device_);
  cudaFree(value_source_offsets_device_);
  cudaFree(csr_columns_device_);
  cudaFree(csr_offsets_device_);
  if(stream_ != nullptr) {
    cudaStreamDestroy(stream_);
  }
}

bool hiopLinSolverSymSparseCuDSS::check_cudss(cudssStatus_t status, const char* operation) const
{
  if(status == CUDSS_STATUS_SUCCESS) {
    return true;
  }
  nlp_->log->printf(hovError, "cuDSS failure during %s: status=%d.\n", operation, static_cast<int>(status));
  return false;
}

bool hiopLinSolverSymSparseCuDSS::check_cuda(cudaError_t status, const char* operation) const
{
  if(status == cudaSuccess) {
    return true;
  }
  nlp_->log->printf(hovError, "CUDA failure during %s: %s.\n", operation, cudaGetErrorString(status));
  return false;
}

bool hiopLinSolverSymSparseCuDSS::initialize()
{
  if(!check_cuda(cudaStreamCreate(&stream_), "creating the cuDSS stream")) {
    return false;
  }
  if(!check_cudss(cudssCreate(&handle_), "creating the handle") ||
     !check_cudss(cudssSetStream(handle_, stream_), "setting the stream") ||
     !check_cudss(cudssConfigCreate(&config_), "creating the configuration") ||
     !check_cudss(cudssDataCreate(handle_, &data_), "creating the data object")) {
    return false;
  }

  cudssPivotType_t pivot_type = CUDSS_PIVOT_BUNCH_KAUFMAN;
  if(!check_cudss(cudssConfigSet(config_, CUDSS_CONFIG_PIVOT_TYPE, &pivot_type, sizeof(pivot_type)),
                   "configuring Bunch-Kaufman pivoting")) {
    return false;
  }

  cudssMatchingAlg_t matching = CUDSS_MATCHING_ALG_AUTO;
  if(!check_cudss(cudssConfigSet(config_, CUDSS_CONFIG_MATCHING_ALG, &matching, sizeof(matching)),
                   "configuring symmetric matching")) {
    return false;
  }

  const std::string ordering = nlp_->options->GetString("linear_solver_sparse_ordering");
  cudssReorderingAlg_t reordering = CUDSS_REORDERING_ALG_DEFAULT;
  if(ordering == "metis") {
    reordering = CUDSS_REORDERING_ALG_NESTED_DISSECTION;
  } else if(ordering == "symamd-cuda" || ordering == "symamd-eigen" || ordering == "amd-ssparse") {
    reordering = CUDSS_REORDERING_ALG_AMD;
  } else {
    nlp_->log->printf(hovWarning,
                      "cuDSS does not support ordering '%s'; using its default ordering.\n",
                      ordering.c_str());
  }

  return check_cudss(cudssConfigSet(config_, CUDSS_CONFIG_REORDERING_ALG, &reordering, sizeof(reordering)),
                     "configuring reordering");
}

void hiopLinSolverSymSparseCuDSS::destroy_cudss_objects()
{
  if(matrix_ != nullptr) {
    cudssMatrixDestroy(matrix_);
    matrix_ = nullptr;
  }
  if(rhs_ != nullptr) {
    cudssMatrixDestroy(rhs_);
    rhs_ = nullptr;
  }
  if(solution_ != nullptr) {
    cudssMatrixDestroy(solution_);
    solution_ = nullptr;
  }
  if(data_ != nullptr && handle_ != nullptr) {
    cudssDataDestroy(handle_, data_);
    data_ = nullptr;
  }
  if(config_ != nullptr) {
    cudssConfigDestroy(config_);
    config_ = nullptr;
  }
  if(handle_ != nullptr) {
    cudssDestroy(handle_);
    handle_ = nullptr;
  }
}

bool hiopLinSolverSymSparseCuDSS::setup_matrix()
{
  if(M_ == nullptr || M_->n() != n_ || M_->m() != n_ || M_->numberOfNonzeros() != input_nnz_) {
    nlp_->log->printf(hovError, "cuDSS received an inconsistent HiOp system matrix.\n");
    return false;
  }

  std::vector<int> rows(static_cast<size_t>(input_nnz_));
  std::vector<int> columns(static_cast<size_t>(input_nnz_));
  if(input_on_device_) {
    if(!check_cuda(cudaMemcpy(rows.data(), M_->i_row(), sizeof(int) * rows.size(), cudaMemcpyDefault),
                   "copying triplet rows to the host") ||
       !check_cuda(cudaMemcpy(columns.data(), M_->j_col(), sizeof(int) * columns.size(), cudaMemcpyDefault),
                   "copying triplet columns to the host")) {
      return false;
    }
  } else {
    std::copy(M_->i_row(), M_->i_row() + input_nnz_, rows.begin());
    std::copy(M_->j_col(), M_->j_col() + input_nnz_, columns.begin());
  }

  std::map<std::pair<int, int>, int> canonical_entries;
  for(int entry = 0; entry < input_nnz_; ++entry) {
    const size_t source = static_cast<size_t>(entry);
    const int row = std::max(rows[source], columns[source]);
    const int column = std::min(rows[source], columns[source]);
    if(row < 0 || row >= n_ || column < 0 || column >= n_) {
      nlp_->log->printf(hovError, "cuDSS received an out-of-range triplet index.\n");
      return false;
    }
    canonical_entries.emplace(std::make_pair(row, column), 0);
  }

  csr_nnz_ = static_cast<int>(canonical_entries.size());
  std::vector<int> csr_offsets(static_cast<size_t>(n_ + 1), 0);
  std::vector<int> csr_columns(static_cast<size_t>(csr_nnz_));
  int csr_entry = 0;
  for(auto& item : canonical_entries) {
    item.second = csr_entry;
    csr_offsets[static_cast<size_t>(item.first.first + 1)]++;
    csr_columns[static_cast<size_t>(csr_entry++)] = item.first.second;
  }
  std::partial_sum(csr_offsets.begin(), csr_offsets.end(), csr_offsets.begin());

  std::vector<int> source_to_csr(static_cast<size_t>(input_nnz_));
  std::vector<int> source_counts(static_cast<size_t>(csr_nnz_), 0);
  for(int entry = 0; entry < input_nnz_; ++entry) {
    const size_t source = static_cast<size_t>(entry);
    const auto key = std::make_pair(std::max(rows[source], columns[source]), std::min(rows[source], columns[source]));
    const int destination = canonical_entries.find(key)->second;
    source_to_csr[static_cast<size_t>(entry)] = destination;
    source_counts[static_cast<size_t>(destination)]++;
  }

  value_source_offsets_host_.assign(static_cast<size_t>(csr_nnz_ + 1), 0);
  for(int entry = 0; entry < csr_nnz_; ++entry) {
    value_source_offsets_host_[static_cast<size_t>(entry + 1)] =
        value_source_offsets_host_[static_cast<size_t>(entry)] + source_counts[static_cast<size_t>(entry)];
  }
  value_sources_host_.resize(static_cast<size_t>(input_nnz_));
  std::vector<int> cursors(value_source_offsets_host_.begin(), value_source_offsets_host_.end() - 1);
  for(int source = 0; source < input_nnz_; ++source) {
    const int destination = source_to_csr[static_cast<size_t>(source)];
    value_sources_host_[static_cast<size_t>(cursors[static_cast<size_t>(destination)]++)] = source;
  }
  csr_values_host_.resize(static_cast<size_t>(csr_nnz_));

  if(!check_cuda(cudaMalloc(reinterpret_cast<void**>(&csr_offsets_device_), sizeof(int) * csr_offsets.size()),
                   "allocating CSR offsets") ||
     !check_cuda(cudaMalloc(reinterpret_cast<void**>(&csr_columns_device_), sizeof(int) * csr_columns.size()),
                   "allocating CSR columns") ||
     !check_cuda(cudaMalloc(reinterpret_cast<void**>(&value_source_offsets_device_),
                           sizeof(int) * value_source_offsets_host_.size()),
                   "allocating CSR source offsets") ||
     !check_cuda(cudaMalloc(reinterpret_cast<void**>(&value_sources_device_), sizeof(int) * value_sources_host_.size()),
                   "allocating CSR source indices") ||
     !check_cuda(cudaMalloc(reinterpret_cast<void**>(&csr_values_device_), sizeof(double) * csr_values_host_.size()),
                   "allocating CSR values") ||
     !check_cuda(cudaMalloc(reinterpret_cast<void**>(&rhs_device_), sizeof(double) * static_cast<size_t>(n_)),
                   "allocating the cuDSS right-hand side") ||
     !check_cuda(cudaMalloc(reinterpret_cast<void**>(&solution_device_), sizeof(double) * static_cast<size_t>(n_)),
                   "allocating the cuDSS solution")) {
    return false;
  }

  if(!check_cuda(cudaMemcpyAsync(csr_offsets_device_,
                                 csr_offsets.data(),
                                 sizeof(int) * csr_offsets.size(),
                                 cudaMemcpyHostToDevice,
                                 stream_),
                   "copying CSR offsets") ||
     !check_cuda(cudaMemcpyAsync(csr_columns_device_,
                                 csr_columns.data(),
                                 sizeof(int) * csr_columns.size(),
                                 cudaMemcpyHostToDevice,
                                 stream_),
                   "copying CSR columns") ||
     !check_cuda(cudaMemcpyAsync(value_source_offsets_device_,
                                 value_source_offsets_host_.data(),
                                 sizeof(int) * value_source_offsets_host_.size(),
                                 cudaMemcpyHostToDevice,
                                 stream_),
                   "copying CSR source offsets") ||
     !check_cuda(cudaMemcpyAsync(value_sources_device_,
                                 value_sources_host_.data(),
                                 sizeof(int) * value_sources_host_.size(),
                                 cudaMemcpyHostToDevice,
                                 stream_),
                   "copying CSR source indices") ||
     !update_matrix_values() ||
     !check_cuda(cudaStreamSynchronize(stream_), "copying matrix data to the device")) {
    return false;
  }

  if(!check_cudss(cudssMatrixCreateCsr(&matrix_,
                                       n_,
                                       n_,
                                       csr_nnz_,
                                       csr_offsets_device_,
                                       nullptr,
                                       csr_columns_device_,
                                       csr_values_device_,
                                       CUDA_R_32I,
                                       CUDA_R_32I,
                                       CUDA_R_64F,
                                       CUDSS_MTYPE_SYMMETRIC,
                                       CUDSS_MVIEW_LOWER,
                                       CUDSS_BASE_ZERO),
                   "creating the sparse matrix") ||
     !check_cudss(cudssMatrixCreateDn(&rhs_, n_, 1, n_, rhs_device_, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR),
                   "creating the right-hand side") ||
     !check_cudss(cudssMatrixCreateDn(&solution_, n_, 1, n_, solution_device_, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR),
                   "creating the solution") ||
     !check_cudss(cudssExecute(handle_, CUDSS_PHASE_ANALYSIS, config_, data_, matrix_, solution_, rhs_),
                   "analyzing the matrix")) {
    return false;
  }

  setup_complete_ = true;
  return true;
}

bool hiopLinSolverSymSparseCuDSS::update_matrix_values()
{
  if(input_on_device_) {
    constexpr int block_size = 256;
    const int grid_size = (csr_nnz_ + block_size - 1) / block_size;
    gather_csr_values<<<grid_size, block_size, 0, stream_>>>(csr_values_device_,
                                                             M_->M(),
                                                             value_source_offsets_device_,
                                                             value_sources_device_,
                                                             csr_nnz_);
    return check_cuda(cudaGetLastError(), "launching the triplet-to-CSR value kernel");
  }

  for(int entry = 0; entry < csr_nnz_; ++entry) {
    double value = 0.0;
    for(int position = value_source_offsets_host_[static_cast<size_t>(entry)];
        position < value_source_offsets_host_[static_cast<size_t>(entry + 1)];
        ++position) {
      value += M_->M()[value_sources_host_[static_cast<size_t>(position)]];
    }
    csr_values_host_[static_cast<size_t>(entry)] = value;
  }
  return check_cuda(cudaMemcpyAsync(csr_values_device_,
                                    csr_values_host_.data(),
                                    sizeof(double) * csr_values_host_.size(),
                                    cudaMemcpyHostToDevice,
                                    stream_),
                    "copying CSR values to the device");
}

bool hiopLinSolverSymSparseCuDSS::get_data_info(int& info) const
{
  size_t size_written = 0;
  return check_cudss(cudssDataGet(handle_, data_, CUDSS_DATA_INFO, &info, sizeof(info), &size_written),
                     "querying device-side status");
}

int hiopLinSolverSymSparseCuDSS::matrixChanged()
{
  factorization_complete_ = false;
  if(!initialized_) {
    return -1;
  }

  nlp_->runStats.linsolv.tmFactTime.start();
  if(!setup_complete_) {
    if(!setup_matrix()) {
      initialized_ = false;
      nlp_->runStats.linsolv.tmFactTime.stop();
      return -1;
    }
  } else if(!update_matrix_values()) {
    nlp_->runStats.linsolv.tmFactTime.stop();
    return -1;
  }

  int info = 0;
  if(!check_cudss(cudssDataSet(handle_, data_, CUDSS_DATA_INFO, &info, sizeof(info)),
                   "clearing device-side status") ||
     !check_cudss(cudssExecute(handle_, CUDSS_PHASE_FACTORIZATION, config_, data_, matrix_, solution_, rhs_),
                   "factorizing the matrix") ||
     !get_data_info(info)) {
    nlp_->runStats.linsolv.tmFactTime.stop();
    return -1;
  }
  nlp_->runStats.linsolv.tmFactTime.stop();

  if(info != 0) {
    nlp_->log->printf(hovWarning, "cuDSS factorization reported device-side info=%d.\n", info);
    return -1;
  }

  nlp_->runStats.linsolv.tmInertiaComp.start();
  int inertia[2] = {0, 0};
  int perturbed_pivots = 0;
  size_t size_written = 0;
  const bool inertia_ok =
      check_cudss(cudssDataGet(handle_, data_, CUDSS_DATA_INERTIA, inertia, sizeof(inertia), &size_written),
                   "querying inertia") &&
      check_cudss(cudssDataGet(handle_,
                               data_,
                               CUDSS_DATA_NPIVOTS,
                               &perturbed_pivots,
                               sizeof(perturbed_pivots),
                               &size_written),
                   "querying perturbed pivots");
  nlp_->runStats.linsolv.tmInertiaComp.stop();

  if(!inertia_ok || inertia[0] + inertia[1] != n_) {
    return -1;
  }
  nlp_->log->printf(hovScalars,
                    "cuDSS inertia positive/negative=%d/%d, perturbed pivots=%d.\n",
                    inertia[0],
                    inertia[1],
                    perturbed_pivots);
  factorization_complete_ = true;
  return inertia[1];
}

bool hiopLinSolverSymSparseCuDSS::solve(hiopVector& x)
{
  if(!factorization_complete_ || x.get_size() != n_ || x.local_data() == nullptr) {
    nlp_->log->printf(hovError, "cuDSS solve requested without a valid factorization or vector.\n");
    return false;
  }

  nlp_->runStats.linsolv.tmTriuSolves.start();
  if(!check_cuda(cudaMemcpyAsync(rhs_device_,
                                 x.local_data(),
                                 sizeof(double) * static_cast<size_t>(n_),
                                 cudaMemcpyDefault,
                                 stream_),
                   "copying the right-hand side")) {
    nlp_->runStats.linsolv.tmTriuSolves.stop();
    return false;
  }

  int info = 0;
  if(!check_cudss(cudssDataSet(handle_, data_, CUDSS_DATA_INFO, &info, sizeof(info)),
                   "clearing device-side status") ||
     !check_cudss(cudssExecute(handle_, CUDSS_PHASE_SOLVE, config_, data_, matrix_, solution_, rhs_),
                   "solving the system") ||
     !get_data_info(info) || info != 0 ||
     !check_cuda(cudaMemcpyAsync(x.local_data(),
                                 solution_device_,
                                 sizeof(double) * static_cast<size_t>(n_),
                                 cudaMemcpyDefault,
                                 stream_),
                   "copying the solution") ||
     !check_cuda(cudaStreamSynchronize(stream_), "synchronizing the cuDSS solve")) {
    if(info != 0) {
      nlp_->log->printf(hovWarning, "cuDSS solve reported device-side info=%d.\n", info);
    }
    nlp_->runStats.linsolv.tmTriuSolves.stop();
    return false;
  }

  nlp_->runStats.linsolv.tmTriuSolves.stop();
  return true;
}

}  // namespace hiop

#endif  // HIOP_USE_CUDSS
