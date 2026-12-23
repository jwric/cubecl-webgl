//! GLSL implementations of functions that GLSL ES 3.00 lacks.

/// A function that kernels can call.
struct Helper {
    name: &'static str,
    source: &'static str,
}

/// Every helper. A helper comes after the ones it calls.
const HELPERS: [Helper; 25] = [
    Helper {
        name: "info_word",
        source: "uint info_word(uint i) { return info[i >> 2u][i & 3u]; }\n",
    },
    Helper {
        name: "count_ones",
        source: "\
uint count_ones(uint x) {
  x -= (x >> 1u) & 0x55555555u;
  x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
  x = (x + (x >> 4u)) & 0x0f0f0f0fu;
  return (x * 0x01010101u) >> 24u;
}
",
    },
    Helper {
        name: "leading_zeros",
        source: "\
uint leading_zeros(uint x) {
  if (x == 0u) return 32u;
  uint n = 0u;
  if (x < 0x00010000u) { n += 16u; x <<= 16u; }
  if (x < 0x01000000u) { n += 8u; x <<= 8u; }
  if (x < 0x10000000u) { n += 4u; x <<= 4u; }
  if (x < 0x40000000u) { n += 2u; x <<= 2u; }
  if (x < 0x80000000u) { n += 1u; }
  return n;
}
",
    },
    Helper {
        name: "trailing_zeros",
        source: "\
uint trailing_zeros(uint x) {
  if (x == 0u) return 32u;
  uint n = 0u;
  if ((x & 0xffffu) == 0u) { n += 16u; x >>= 16u; }
  if ((x & 0xffu) == 0u) { n += 8u; x >>= 8u; }
  if ((x & 0xfu) == 0u) { n += 4u; x >>= 4u; }
  if ((x & 3u) == 0u) { n += 2u; x >>= 2u; }
  return n + 1u - (x & 1u);
}
",
    },
    Helper {
        name: "find_first_set",
        source: "\
uint find_first_set(uint x) { return x == 0u ? 0u : trailing_zeros(x) + 1u; }
",
    },
    Helper {
        name: "reverse_bits",
        source: "\
uint reverse_bits(uint x) {
  x = ((x >> 1u) & 0x55555555u) | ((x & 0x55555555u) << 1u);
  x = ((x >> 2u) & 0x33333333u) | ((x & 0x33333333u) << 2u);
  x = ((x >> 4u) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4u);
  x = ((x >> 8u) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8u);
  return (x >> 16u) | (x << 16u);
}
",
    },
    Helper {
        // Scales in two steps, because the power of two for a large exponent doesn't fit in a
        // float.
        name: "ldexp_bits",
        source: "\
float power_of_two(int e) { return uintBitsToFloat(uint(e + 127) << 23u); }
float ldexp_bits(float x, int e) {
  int n = min(max(e, -252), 254);
  int half_n = n / 2;
  return x * power_of_two(half_n) * power_of_two(n - half_n);
}
float ldexp_bits(float x, uint e) { return ldexp_bits(x, int(e)); }
",
    },
    Helper {
        // Keeps the driver from fusing a product with the sum it goes to, which would skip its
        // rounding.
        name: "own_rounding",
        source: "\
float own_rounding(float x) { return uintBitsToFloat(floatBitsToUint(x) ^ HIDDEN_ZERO); }
vec2 own_rounding(vec2 x) { return uintBitsToFloat(floatBitsToUint(x) ^ HIDDEN_ZERO); }
vec3 own_rounding(vec3 x) { return uintBitsToFloat(floatBitsToUint(x) ^ HIDDEN_ZERO); }
vec4 own_rounding(vec4 x) { return uintBitsToFloat(floatBitsToUint(x) ^ HIDDEN_ZERO); }
",
    },
    Helper {
        // Hides the value of an integer from the optimizer, even if it is constant.
        name: "hidden_integer",
        source: "\
uint hidden_integer(uint x) { return x ^ HIDDEN_ZERO; }
uvec2 hidden_integer(uvec2 x) { return x ^ HIDDEN_ZERO; }
uvec3 hidden_integer(uvec3 x) { return x ^ HIDDEN_ZERO; }
uvec4 hidden_integer(uvec4 x) { return x ^ HIDDEN_ZERO; }
int hidden_integer(int x) { return x ^ int(HIDDEN_ZERO); }
ivec2 hidden_integer(ivec2 x) { return x ^ int(HIDDEN_ZERO); }
ivec3 hidden_integer(ivec3 x) { return x ^ int(HIDDEN_ZERO); }
ivec4 hidden_integer(ivec4 x) { return x ^ int(HIDDEN_ZERO); }
",
    },
    Helper {
        // Computes `x - x`, which drivers fold to zero for every `x`.
        name: "self_difference",
        source: "\
float self_difference(float x) {
  bool is_finite = (floatBitsToUint(x) & 0x7f800000u) != 0x7f800000u;
  return is_finite ? 0.0 : uintBitsToFloat(0x7fc00000u | HIDDEN_ZERO);
}
",
    },
    Helper {
        // Some drivers divide infinity by infinity for a large `x`, and some treat NaN as a number.
        // Above 10, `tanh` rounds to 1.
        name: "safe_tanh",
        source: "\
float safe_tanh(float x) {
  bool is_nan = (floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u;
  return is_nan ? x : abs(x) > 10.0 ? sign(x) : tanh(x);
}
",
    },
    Helper {
        name: "is_not_number",
        source: "bool is_not_number(uint x) { return (x & 0x7fffffffu) > 0x7f800000u; }\n",
    },
    Helper {
        name: "atomic_add",
        source: "\
uint atomic_add(uint held, uint value, uint sought) {
  return held + value;
}
",
    },
    Helper {
        name: "atomic_add_float",
        source: "\
uint atomic_add_float(uint held, uint value, uint sought) {
  return floatBitsToUint(uintBitsToFloat(held) + uintBitsToFloat(value));
}
",
    },
    Helper {
        name: "atomic_min_uint",
        source: "\
uint atomic_min_uint(uint held, uint value, uint sought) {
  return min(held, value);
}
",
    },
    Helper {
        name: "atomic_min_int",
        source: "\
uint atomic_min_int(uint held, uint value, uint sought) {
  return uint(min(int(held), int(value)));
}
",
    },
    Helper {
        name: "atomic_min_float",
        source: "\
uint atomic_min_float(uint held, uint value, uint sought) {
  return is_not_number(held) || uintBitsToFloat(value) < uintBitsToFloat(held) ? value : held;
}
",
    },
    Helper {
        name: "atomic_max_uint",
        source: "\
uint atomic_max_uint(uint held, uint value, uint sought) {
  return max(held, value);
}
",
    },
    Helper {
        name: "atomic_max_int",
        source: "\
uint atomic_max_int(uint held, uint value, uint sought) {
  return uint(max(int(held), int(value)));
}
",
    },
    Helper {
        name: "atomic_max_float",
        source: "\
uint atomic_max_float(uint held, uint value, uint sought) {
  return is_not_number(held) || uintBitsToFloat(value) > uintBitsToFloat(held) ? value : held;
}
",
    },
    Helper {
        name: "atomic_and",
        source: "\
uint atomic_and(uint held, uint value, uint sought) {
  return held & value;
}
",
    },
    Helper {
        name: "atomic_or",
        source: "\
uint atomic_or(uint held, uint value, uint sought) {
  return held | value;
}
",
    },
    Helper {
        name: "atomic_xor",
        source: "\
uint atomic_xor(uint held, uint value, uint sought) {
  return held ^ value;
}
",
    },
    Helper {
        name: "atomic_exchange",
        source: "\
uint atomic_exchange(uint held, uint value, uint sought) {
  return value;
}
",
    },
    Helper {
        name: "atomic_compare_exchange",
        source: "\
uint atomic_compare_exchange(uint held, uint value, uint sought) {
  return held == sought ? value : held;
}
",
    },
];

/// Returns the source of the helpers that `body` calls, including the ones they call.
pub fn helper_sources(body: &str) -> String {
    let mut sources: Vec<&str> = Vec::new();
    for helper in HELPERS.iter().rev() {
        let call = format!("{}(", helper.name);
        let is_called = |source: &&str| source.contains(&call);
        if is_called(&body) || sources.iter().any(is_called) {
            sources.push(helper.source);
        }
    }
    sources.into_iter().rev().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_helper_brings_the_ones_it_calls_before_it() {
        let sources = helper_sources("uint v = find_first_set(x);");
        let inner = sources.find("uint trailing_zeros(").expect("it is called");
        let outer = sources.find("uint find_first_set(").expect("it is called");
        assert!(inner < outer);
        assert!(!sources.contains("count_ones"));
    }
}
