#pragma once

// The Ubuntu 22.04 runner has C++20 but its libstdc++ lacks <format>.
// PyTorch provides fmt under torch/include on both host architectures.
#if __has_include(<format>)
#include <format>
namespace dg_fmt = std;
#else
#include <fmt/format.h>
namespace dg_fmt = fmt;
#endif
