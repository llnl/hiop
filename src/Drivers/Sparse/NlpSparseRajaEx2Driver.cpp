#include "NlpSparseRajaEx2.hpp"
#include "hiopNlpFormulation.hpp"
#include "hiopAlgFilterIPM.hpp"

#include <cmath>
#include <cstdlib>
#include <string>

#include <umpire/Allocator.hpp>
#include <umpire/ResourceManager.hpp>
#include <RAJA/RAJA.hpp>

using namespace hiop;

static bool self_check(size_type n, double obj_value, const bool inertia_free);

static bool parse_arguments(int argc,
                            char** argv,
                            size_type& n,
                            bool& self_check,
                            bool& inertia_free,
                            bool& use_resolve_cuda_glu,
                            bool& use_resolve_cuda_rf,
                            bool& use_resolve_hip,
                            bool& use_hykkt,
                            bool& use_cudss,
                            bool& use_ginkgo,
                            bool& use_ginkgo_cuda,
                            bool& use_ginkgo_hip)
{
  self_check = false;
  n = 3;
  inertia_free = false;
  use_resolve_cuda_glu = false;
  use_resolve_cuda_rf = false;
  use_resolve_hip = false;
  use_hykkt = false;
  use_cudss = false;
  use_ginkgo = false;
  use_ginkgo_cuda = false;
  use_ginkgo_hip = false;
  switch(argc) {
    case 1:
      // no arguments
      return true;
      break;
    case 5:  // 4 arguments
    {
      if(std::string(argv[4]) == "-selfcheck") {
        self_check = true;
      } else if(std::string(argv[4]) == "-inertiafree") {
        inertia_free = true;
      } else if(std::string(argv[4]) == "-resolve_cuda_glu") {
        use_resolve_cuda_glu = true;
      } else if(std::string(argv[4]) == "-resolve_cuda_rf") {
        use_resolve_cuda_rf = true;
      } else if(std::string(argv[4]) == "-resolve_hip") {
        use_resolve_hip = true;
      } else if(std::string(argv[4]) == "-hykkt") {
        use_hykkt = true;
      } else if(std::string(argv[4]) == "-cudss") {
        use_cudss = true;
      } else if(std::string(argv[4]) == "-ginkgo") {
        use_ginkgo = true;
      } else if(std::string(argv[4]) == "-ginkgo_cuda") {
        use_ginkgo = true;
        use_ginkgo_cuda = true;
      } else if(std::string(argv[4]) == "-ginkgo_hip") {
        use_ginkgo = true;
        use_ginkgo_hip = true;
      } else {
        n = std::atoi(argv[4]);
        if(n <= 0) {
          return false;
        }
      }
    }
    case 4:  // 3 arguments
    {
      if(std::string(argv[3]) == "-selfcheck") {
        self_check = true;
      } else if(std::string(argv[3]) == "-inertiafree") {
        inertia_free = true;
      } else if(std::string(argv[3]) == "-resolve_cuda_glu") {
        use_resolve_cuda_glu = true;
      } else if(std::string(argv[3]) == "-resolve_cuda_rf") {
        use_resolve_cuda_rf = true;
      } else if(std::string(argv[3]) == "-resolve_hip") {
        use_resolve_hip = true;
      } else if(std::string(argv[3]) == "-hykkt") {
        use_hykkt = true;
      } else if(std::string(argv[3]) == "-cudss") {
        use_cudss = true;
      } else if(std::string(argv[3]) == "-ginkgo") {
        use_ginkgo = true;
      } else if(std::string(argv[3]) == "-ginkgo_cuda") {
        use_ginkgo = true;
        use_ginkgo_cuda = true;
      } else if(std::string(argv[3]) == "-ginkgo_hip") {
        use_ginkgo = true;
        use_ginkgo_hip = true;
      } else {
        n = std::atoi(argv[3]);
        if(n <= 0) {
          return false;
        }
      }
    }
    case 3:  // 2 arguments
    {
      if(std::string(argv[2]) == "-selfcheck") {
        self_check = true;
      } else if(std::string(argv[2]) == "-inertiafree") {
        inertia_free = true;
      } else if(std::string(argv[2]) == "-resolve_cuda_glu") {
        use_resolve_cuda_glu = true;
      } else if(std::string(argv[2]) == "-resolve_cuda_rf") {
        use_resolve_cuda_rf = true;
      } else if(std::string(argv[2]) == "-resolve_hip") {
        use_resolve_hip = true;
      } else if(std::string(argv[2]) == "-hykkt") {
        use_hykkt = true;
      } else if(std::string(argv[2]) == "-cudss") {
        use_cudss = true;
      } else if(std::string(argv[2]) == "-ginkgo") {
        use_ginkgo = true;
      } else if(std::string(argv[2]) == "-ginkgo_cuda") {
        use_ginkgo = true;
        use_ginkgo_cuda = true;
      } else if(std::string(argv[2]) == "-ginkgo_hip") {
        use_ginkgo = true;
        use_ginkgo_hip = true;
      } else {
        n = std::atoi(argv[2]);
        if(n <= 0) {
          return false;
        }
      }
    }
    case 2:  // 1 argument
    {
      if(std::string(argv[1]) == "-selfcheck") {
        self_check = true;
      } else if(std::string(argv[1]) == "-inertiafree") {
        inertia_free = true;
      } else if(std::string(argv[1]) == "-resolve_cuda_glu") {
        use_resolve_cuda_glu = true;
      } else if(std::string(argv[1]) == "-resolve_cuda_rf") {
        use_resolve_cuda_rf = true;
      } else if(std::string(argv[1]) == "-resolve_hip") {
        use_resolve_hip = true;
      } else if(std::string(argv[1]) == "-hykkt") {
        use_hykkt = true;
      } else if(std::string(argv[1]) == "-cudss") {
        use_cudss = true;
      } else if(std::string(argv[1]) == "-ginkgo") {
        use_ginkgo = true;
      } else if(std::string(argv[1]) == "-ginkgo_cuda") {
        use_ginkgo = true;
        use_ginkgo_cuda = true;
      } else if(std::string(argv[1]) == "-ginkgo_hip") {
        use_ginkgo = true;
        use_ginkgo_hip = true;
      } else {
        n = std::atoi(argv[1]);
        if(n <= 0) {
          return false;
        }
      }
    } break;
    default:
      return false;  // 4 or more arguments
  }

#ifndef HIOP_USE_RESOLVE
  if(use_resolve_cuda_glu || use_resolve_cuda_rf || use_resolve_hip || use_hykkt) {
    printf("HiOp built without ReSolve support. ");
    printf("Using default linear solver ...\n");
    use_resolve_cuda_glu = false;
    use_resolve_cuda_rf = false;
    use_resolve_hip = false;
    use_hykkt = false;
  }
#endif

#ifndef HIOP_USE_CUDSS
  if(use_cudss) {
    printf("HiOp built without cuDSS support. Using default linear solver ...\n");
    use_cudss = false;
  }
#endif

// CUDA solver options require CUDA support.
#ifndef HIOP_USE_CUDA
  if(use_resolve_cuda_glu) {
    printf("HiOp built without CUDA support. ");
    printf("Using default instead of ReSolve ...\n");
    use_resolve_cuda_glu = false;
  }
  if(use_resolve_cuda_rf) {
    printf("HiOp built without CUDA support. ");
    printf("Using default instead of ReSolve ...\n");
    use_resolve_cuda_rf = false;
  }
#endif

// ReSolve HIP RF requires HIP support.
#ifndef HIOP_USE_HIP
  if(use_resolve_hip) {
    printf("HiOp built without HIP support. ");
    printf("Using default instead of ReSolve ...\n");
    use_resolve_hip = false;
  }
#endif

  // Sparse LU solvers require the inertia-free approach.
  if((use_resolve_cuda_glu || use_resolve_cuda_rf || use_resolve_hip || use_hykkt) && !(inertia_free)) {
    inertia_free = true;
    printf("Selected sparse solver requires the inertia-free approach. ");
    printf("Enabling now ...\n");
  }

  // ReSolve supports either CUDA GLU or an RF backend.
  // If both are requested, keep GLU.
  if(use_resolve_cuda_glu && (use_resolve_cuda_rf || use_resolve_hip)) {
    use_resolve_cuda_rf = false;
    use_resolve_hip = false;

    printf("You can select either GLU or RF refactorization with ReSolve, not both. ");
    printf("Using CUDA GLU ...\n");
  }

  // ReSolve RF can use either CUDA or HIP.
  // If both are requested, keep CUDA.
  if(use_resolve_cuda_rf && use_resolve_hip) {
    use_resolve_hip = false;

    printf("You can select either CUDA RF or HIP RF with ReSolve, not both. ");
    printf("Using CUDA RF ...\n");
  }

// If Ginkgo is not available, de-select it.
#ifndef HIOP_USE_GINKGO
  if(use_ginkgo) {
    printf("HiOp not built with GINKGO support, using default linear solver ...\n");
    use_ginkgo = false;
  }
#endif

  // If Ginkgo was selected, but inertia free approach was not, add inertia-free
  if(use_ginkgo && !(inertia_free)) {
    inertia_free = true;
    printf("LU solver from GINKGO library requires inertia free approach. ");
    printf("Enabling now ...\n");
  }

  return true;
};

static void usage(const char* exeName)
{
  printf("hiOp driver %s that solves a synthetic convex problem of variable size.\n", exeName);
  printf("Usage: \n");
  printf("  '$ %s problem_size -inertiafree -selfcheck'\n", exeName);
  printf("Arguments:\n");
  printf("  'problem_size': number of decision variables [optional, default is 50]\n");
  printf("  '-inertiafree': indicate if inertia free approach should be used [optional]\n");
  printf(
      "  '-selfcheck': compares the optimal objective with a previously saved value for the "
      "problem specified by 'problem_size'. [optional]\n");
  printf(
      "  '-resolve_cuda_glu': use ReSolve linear solver with KLU factorization and cusolverGLU refactorization "
      "[optional]\n");
  printf(
      "  '-resolve_cuda_rf' : use ReSolve linear solver with KLU factorization and cusolverRf refactorization "
      "[optional]\n");
  printf(
      "  '-resolve_hip' : use ReSolve linear solver with KLU factorization and rocSOLVER RF refactorization "
      "[optional]\n");
  printf("  '-hykkt': use ReSolve HyKKT linear solver [optional]\n");
  printf("  '-cudss': use NVIDIA cuDSS with inertia correction [optional]\n");
  printf("  '-ginkgo': use GINKGO linear solver [optional]\n");
}

int main(int argc, char** argv)
{
  int rank = 0;
#ifdef HIOP_USE_MPI
  MPI_Init(&argc, &argv);
  int comm_size;
  int ierr = MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
  assert(MPI_SUCCESS == ierr);
  if(comm_size != 1) {
    printf(
        "[error] driver detected more than one rank but the driver should be run "
        "in serial only; will exit\n");
    MPI_Finalize();
    return 1;
  }
#endif

  // Set memory space where to create models and perform NLP solve
#ifdef HIOP_USE_GPU
  std::string mem_space = "device";
#else
  std::string mem_space = "host";
#endif

  bool selfCheck = false;
  size_type n = 50;
  bool inertia_free = false;
  bool use_resolve_cuda_glu = false;
  bool use_resolve_cuda_rf = false;
  bool use_resolve_hip = false;
  bool use_hykkt = false;
  bool use_cudss = false;
  bool use_ginkgo = false;
  bool use_ginkgo_cuda = false;
  bool use_ginkgo_hip = false;
  if(!parse_arguments(argc,
                      argv,
                      n,
                      selfCheck,
                      inertia_free,
                      use_resolve_cuda_glu,
                      use_resolve_cuda_rf,
                      use_resolve_hip,
                      use_hykkt,
                      use_cudss,
                      use_ginkgo,
                      use_ginkgo_cuda,
                      use_ginkgo_hip)) {
    usage(argv[0]);
#ifdef HIOP_USE_MPI
    MPI_Finalize();
#endif
    return 1;
  }

  bool convex_obj = false;
  bool rankdefic_Jac_eq = true;
  bool rankdefic_Jac_ineq = true;
  double scal_neg_obj = 0.1;

  // first test
  {
    SparseRajaEx2 nlp_interface(mem_space, n, convex_obj, rankdefic_Jac_eq, rankdefic_Jac_ineq, scal_neg_obj);
    hiopNlpSparse nlp(nlp_interface);
    nlp.options->SetStringValue("compute_mode", "gpu");
    nlp.options->SetStringValue("KKTLinsys", "xdycyd");

    // lsq initialization of the duals fails for this example since the Jacobian is rank deficient
    // use zero initialization
    // ReSolve uses the same refactorization option string; the solver name selects the backend.
    const bool use_resolve = use_resolve_cuda_glu || use_resolve_cuda_rf || use_resolve_hip;

    if(use_cudss) {
      nlp.options->SetStringValue("linear_solver_sparse", "cudss");
    } else if(use_hykkt) {
      nlp.options->SetStringValue("linear_solver_sparse", "hykkt");
      nlp.options->SetIntegerValue("ir_outer_maxit", 0);
    } else if(use_resolve) {
      nlp.options->SetStringValue("linear_solver_sparse", "resolve");
    }

    if(use_resolve_cuda_glu) {
      nlp.options->SetStringValue("resolve_refactorization", "glu");
    } else if(use_resolve_cuda_rf || use_resolve_hip) {
      nlp.options->SetStringValue("resolve_refactorization", "rf");
      nlp.options->SetIntegerValue("ir_outer_maxit", 0);
    }

    // Inner iterative refinement for RF-based sparse solver paths.
    if(use_resolve_cuda_rf || use_resolve_hip) {
      nlp.options->SetIntegerValue("ir_inner_maxit", 5);
      nlp.options->SetIntegerValue("ir_inner_conv_cond", 2);
      nlp.options->SetStringValue("ir_inner_gs_scheme", "cgs2");
      nlp.options->SetNumericValue("ir_inner_tol", 1e-8);
    }

    nlp.options->SetStringValue("duals_init", "zero");
    nlp.options->SetStringValue("mem_space", "device");
    if(use_cudss) {
      nlp.options->SetStringValue("fact_acceptor", "inertia_correction");
    } else {
      nlp.options->SetStringValue("fact_acceptor", "inertia_free");
    }
    nlp.options->SetStringValue("linsol_mode", "speculative");

    hiopAlgFilterIPMNewton solver(&nlp);
    hiopSolveStatus status = solver.run();

    double obj_value = solver.getObjective();

    if(status < 0) {
      if(rank == 0) {
        printf("solver returned negative solve status: %d (with objective is %18.12e)\n", status, obj_value);
      }
#ifdef HIOP_USE_MPI
      MPI_Finalize();
#endif
      return -1;
    }

    // this is used for "regression" testing when the driver is called with -selfcheck
    if(selfCheck) {
      if(!self_check(n, obj_value, inertia_free)) {
#ifdef HIOP_USE_MPI
        MPI_Finalize();
#endif
        return -1;
      }
    } else {
      if(rank == 0) {
        printf("Optimal objective: %22.14e. Solver status: %d\n", obj_value, status);
      }
    }
  }

#ifdef HIOP_USE_MPI
  MPI_Finalize();
#endif

  return 0;
}

static bool self_check(size_type n, double objval, const bool inertia_free)
{
#define num_n_saved 3  // keep this is sync with n_saved and objval_saved
  const size_type n_saved[] = {50, 500, 10000};
  const double objval_saved[] = {8.7754974e+00, 6.4322371e+01, 1.2369786e+03};

#define relerr 1e-6
  bool found = false;
  for(int it = 0; it < num_n_saved; it++) {
    if(n_saved[it] == n) {
      found = true;
      const double error = std::fabs((objval_saved[it] - objval) / (1 + objval_saved[it]));
      if(!std::isfinite(objval) || !std::isfinite(error) || error > relerr) {
        printf(
            "selfcheck failure. Objective (%18.12e) does not agree (%d digits) with the saved value (%18.12e) for n=%d.\n",
            objval,
            -(int)log10(relerr),
            objval_saved[it],
            n);
        return false;
      } else {
        printf("selfcheck success (%d digits)\n", -(int)log10(relerr));
      }
      break;
    }
  }

  if(!found) {
    printf("selfcheck: driver does not have the objective for n=%d saved. BTW, obj=%18.12e was obtained for this n.\n",
           n,
           objval);
    return false;
  }

  return true;
}
