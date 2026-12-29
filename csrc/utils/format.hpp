#pragma once

#include <string_view>
#include <type_traits>

#include <magic_enum/magic_enum.hpp>

#include "format_backend.hpp"

template <typename E>
    requires std::is_enum_v<std::decay_t<E>>
struct dg_fmt::formatter<E, char> : dg_fmt::formatter<std::string_view, char> {
    template <typename FormatContext>
    auto format(E value, FormatContext& context) const {
        using D = std::decay_t<E>;
        return dg_fmt::format_to(
            context.out(), "{}::{}", magic_enum::enum_type_name<D>(), magic_enum::enum_name<D>(value));
    }
};
