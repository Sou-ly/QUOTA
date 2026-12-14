#include <torch/extension.h>
// official quiptools (quiptools_e8p_gemv.cu, compiled unmodified)
torch::Tensor decode_matvec_e8p(torch::Tensor x, torch::Tensor weights_compressed,
                                torch::Tensor codebook_abs);
torch::Tensor decompress_packed_e8p(torch::Tensor weights_compressed, torch::Tensor codebook_abs);
// Fused mixture
torch::Tensor mix_matvec_e8p(torch::Tensor x, torch::Tensor e1, torch::Tensor e2, torch::Tensor r3,
                             torch::Tensor cb_abs, torch::Tensor lut, torch::Tensor perm,
                             int64_t T2, int64_t T3, int64_t T4, int64_t Nout, double s2, double s3,
                             double s4, double rs3, double rs4);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode_matvec_e8p", &decode_matvec_e8p, "official QuIP# E8P matvec");
  m.def("decompress_packed_e8p", &decompress_packed_e8p, "official QuIP# E8P decompress");
  m.def("mix_matvec_e8p", &mix_matvec_e8p, "Fused 2/3/4-bit QuIP#-format matvec");
}
