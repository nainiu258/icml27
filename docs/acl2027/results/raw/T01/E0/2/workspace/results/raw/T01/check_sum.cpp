// Local numerical check helper (not part of the task sources).
#include <stdio.h>
#include <stdlib.h>
#include "platform.h"
#include "layer.h"
#include "layer/innerproduct.h"
#include "paramdict.h"
#include "modelbin.h"
#include "mat.h"
#include "cpu.h"

using namespace ncnn;

static unsigned int st = 20270101u;
static float rnd()
{
    st = st * 1103515245u + 12345u;
    return (float)((st >> 16) & 0xffffu) / 32768.f - 1.f;
}

int main(int argc, char** argv)
{
    if (argc < 5) return 2;
    int num_input = atoi(argv[1]);
    int num_output = atoi(argv[2]);
    int packing = atoi(argv[3]);
    int fp16s = atoi(argv[4]);

    Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = packing;
    opt.use_fp16_storage = fp16s;
    opt.use_fp16_arithmetic = 0;
    opt.use_int8_inference = 0;

    Mat weights(num_input * num_output);
    Mat bias(num_output);
    for (int i = 0; i < num_input * num_output; i++) weights[i] = rnd() * 0.5f;
    for (int i = 0; i < num_output; i++) bias[i] = rnd() * 0.1f;
    Mat warray[2] = {weights, bias};

    Layer* op = create_layer("InnerProduct");
    ParamDict pd;
    pd.set(0, num_output);
    pd.set(1, 1);
    pd.set(2, num_input * num_output);
    pd.set(9, 0);
    op->load_param(pd);
    ModelBinFromMatArray mb(warray);
    op->load_model(mb);
    op->create_pipeline(opt);

    Mat bottom(num_input);
    for (int i = 0; i < num_input; i++) bottom[i] = rnd();

    Mat top;
    int ret = op->forward(bottom, top, opt);
    if (ret != 0) { printf("forward failed %d\n", ret); return 3; }

    int nout = (int)top.total() * top.elempack;
    double checksum = 0.0;
    for (int i = 0; i < nout; i++) checksum += (double)((const float*)top.data)[i];
    printf("shape=%d %d packing=%d fp16s=%d total=%d checksum=%.9f\n",
           num_input, num_output, packing, fp16s, nout, checksum);
    for (int i = 0; i < nout; i++) printf("  v%d=%.9f\n", i, (double)((const float*)top.data)[i]);

    op->destroy_pipeline(opt);
    delete op;
    return 0;
}
