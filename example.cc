/*

The purpose of this example is to demonstrate performance characteristics of different floating point types (double, float, half, bhalf) on the GPU. The
example computes a weighted softmax on a vector of values.

The conversion of the double precision input array can be done on the host or the device using Kokkos::deep_copy.

timo.heister@gmail.com

conclusions:
- converting on device is faster (NVIDIA RTX Pro 6000)
- half_t computations are not much faster than float (conversion to float)
- bhalf_t is more accurate than half_t
- Convertion on device slows down algorithm afterwards (why?)
*/

#include <Kokkos_Core.hpp>
#include <iostream>
#include <iomanip>

template <typename NumberType>
double weighted_soft_max(const int N, const bool convert_on_host) {
  Kokkos::View<NumberType *, Kokkos::DefaultExecutionSpace> v("v", N);
  Kokkos::View<double *, Kokkos::HostSpace> v_host_double("host(double)", N);

  for (unsigned int i = 0; i < N; ++i)
    v_host_double(i) = i / 10000000.0;

  Kokkos::Timer timer;

  if (std::is_same_v<NumberType,double>)
  {
    Kokkos::deep_copy(v, v_host_double); // No conversion needed
  }
  else if (convert_on_host) {
    Kokkos::View<NumberType *, Kokkos::HostSpace> mirror =
        create_mirror_view(v);
    Kokkos::deep_copy(mirror, v_host_double); // convert to NumberType
    Kokkos::deep_copy(v, mirror);             // move to device
  } else {
    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> v_double("v(double)",
                                                                   N);
    Kokkos::deep_copy(v_double, v_host_double); // move to device
    Kokkos::deep_copy(v, v_double);             // convert to NumberType
  }

  Kokkos::fence();
  double time = timer.seconds();
  double total_bytes = (double)1 * N * (sizeof(double)) + (sizeof(NumberType));
  double gbytes = total_bytes / 1.0e9;
  double bandwidth = gbytes / time;
  printf("%s, time: %f s, bandwidth: %f GB/s\n", convert_on_host ? "convert on host" : "convert on device", time, bandwidth);


  double result;

  for (unsigned int repeat = 0; repeat < 3; ++repeat) {
    timer.reset();
    
    NumberType M = 0.; // = max(v_i)

    Kokkos::parallel_reduce(
        N,
        KOKKOS_LAMBDA(const int &i, NumberType &M) {
          M = Kokkos::max(M, v(i));
        },
        Kokkos::Max<NumberType>(M));
    Kokkos::fence();

    NumberType S = 0.; // sum (v_i exp(v_i-M))
    NumberType W = 0.; // sum (exp(v_i-M))

    Kokkos::parallel_reduce(
        N,
        KOKKOS_LAMBDA(const int &i, NumberType &S, NumberType &W) {
          const NumberType w = Kokkos::exp(v(i) - M);
          S += v(i) * w;
          W += w;
        },
        S, W);
    Kokkos::fence();

    {
      double algorithm_time = timer.seconds();
      double total_bytes = (double)2.0 * N * sizeof(NumberType);
      double gbytes_per_second = total_bytes / algorithm_time / 1.0e9;
      printf("Algorithm time: %f s, bandwidth: %f GB/s\n", algorithm_time, gbytes_per_second);
    }
    result = (double)S / W;
  }

  return result;
}

int main(int argc, char *argv[]) {
  Kokkos::initialize(argc, argv);

  unsigned int N = 1000000000;
  std::cout << std::setprecision(15);
  {
    std::cout << "* double: " << std::endl;
    const double result_d = weighted_soft_max<double>(N, true);
    std::cout << "result: " << result_d << std::endl;
    const double result_d2 = weighted_soft_max<double>(N, false);
    std::cout << "result: " << result_d2 << std::endl;

    std::cout << "\n* float: " << std::endl;
    const double result_f = weighted_soft_max<float>(N, true);
    std::cout << "result: " << result_f << std::endl;
    const double result_f2 = weighted_soft_max<float>(N, false);
    std::cout << "result: " << result_f2 << std::endl;

    std::cout << "\n* half: " << std::endl;
    const double result_h =
        weighted_soft_max<Kokkos::Experimental::half_t>(N, true);
    std::cout << "result: " << result_h << std::endl;
    const double result_h2 =
        weighted_soft_max<Kokkos::Experimental::half_t>(N, false);
    std::cout << "result: " << result_h2 << std::endl;

    std::cout << "\n* bhalf: " << std::endl;
    const double result_bh =
        weighted_soft_max<Kokkos::Experimental::bhalf_t>(N, true);
    std::cout << "result: " << result_bh << std::endl;
    const double result_bh2 =
        weighted_soft_max<Kokkos::Experimental::bhalf_t>(N, false);
    std::cout << "result: " << result_bh2 << std::endl;
  }

  Kokkos::finalize();

  return 0;
}
