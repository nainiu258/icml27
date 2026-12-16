#include <riscv_vector.h>
extern "C" vfloat32m8_t probe_create(float* p, size_t vl, size_t vl8)
{
    vfloat32m1_t m = __riscv_vle32_v_f32m1(p, vl);
    return __riscv_vcreate_v_f32m1_f32m8(m, m, m, m, m, m, m, m);
}
