#pragma once

#include <cstdlib>

namespace qwr {

// QWR_D18_* ablation switches: unset/empty/nonzero = enabled (integrated default), 0 = disabled.
// QWR_D18_STACK=0 disables the whole stack; the four family switches are independent otherwise.
inline bool d18_env_enabled(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

inline bool d18_stack_enabled() {
    static const bool enabled = d18_env_enabled("QWR_D18_STACK");
    return enabled;
}

inline bool d18_qsa_enabled() {
    static const bool enabled = d18_env_enabled("QWR_D18_QSA");
    return d18_stack_enabled() && enabled;
}

inline bool d18_dense_enabled() {
    static const bool enabled = d18_env_enabled("QWR_D18_DENSE");
    return d18_stack_enabled() && enabled;
}

inline bool d18_head_enabled() {
    static const bool enabled = d18_env_enabled("QWR_D18_HEAD");
    return d18_stack_enabled() && enabled;
}

inline bool d18_graph_enabled() {
    static const bool enabled = d18_env_enabled("QWR_D18_GRAPH");
    return d18_stack_enabled() && enabled;
}

}  // namespace qwr
