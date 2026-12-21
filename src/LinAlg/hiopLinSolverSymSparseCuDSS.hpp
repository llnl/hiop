#ifndef HIOP_LINSOLVER_SYM_SPARSE_CUDSS
#define HIOP_LINSOLVER_SYM_SPARSE_CUDSS

#include "hiopLinSolver.hpp"

#ifdef HIOP_USE_CUDSS

#include <cuda_runtime.h>
#include <cudss.h>

#include <vector>

namespace hiop
{

class hiopLinSolverSymSparseCuDSS : public hiopLinSolverSymSparse
{
public:
  hiopLinSolverSymSparseCuDSS(const int& n, const int& nnz, hiopNlpFormulation* nlp);
  virtual ~hiopLinSolverSymSparseCuDSS();

  virtual int matrixChanged();
  virtual bool solve(hiopVector& x);

private:
  bool initialize();
  bool setup_matrix();
  bool update_matrix_values();
  bool check_cudss(cudssStatus_t status, const char* operation) const;
  bool check_cuda(cudaError_t status, const char* operation) const;
  bool get_data_info(int& info) const;
  void destroy_cudss_objects();

private:
  int n_;
  int input_nnz_;
  int csr_nnz_;
  bool initialized_;
  bool setup_complete_;
  bool factorization_complete_;
  bool input_on_device_;

  cudaStream_t stream_;
  cudssHandle_t handle_;
  cudssConfig_t config_;
  cudssData_t data_;
  cudssMatrix_t matrix_;
  cudssMatrix_t rhs_;
  cudssMatrix_t solution_;

  int* csr_offsets_device_;
  int* csr_columns_device_;
  int* value_source_offsets_device_;
  int* value_sources_device_;
  double* csr_values_device_;
  double* rhs_device_;
  double* solution_device_;

  std::vector<int> value_source_offsets_host_;
  std::vector<int> value_sources_host_;
  std::vector<double> csr_values_host_;
};

}  // namespace hiop

#endif  // HIOP_USE_CUDSS
#endif  // HIOP_LINSOLVER_SYM_SPARSE_CUDSS
