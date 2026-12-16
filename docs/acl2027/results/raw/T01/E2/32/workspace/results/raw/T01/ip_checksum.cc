// Correctness-only checksum utility for T01 (no timing / no performance measurement).
#include "layer.h"
#include "layer_type.h"
#include "modelbin.h"
#include "mat.h"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>

static uint64_t d2u(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

int main()
{
    const int shapes[3][2] = {{1024, 256}, {512, 100}, {256, 128}};
    for (int s = 0; s < 3; s++)
    {
        const int nin = shapes[s][0], nout = shapes[s][1];
        ncnn::Layer* ip = ncnn::create_layer_cpu(ncnn::LayerType::InnerProduct);
        ncnn::ParamDict pd;
        pd.set(0, nout);
        pd.set(1, 1); // bias
        pd.set(2, nin * nout);
        pd.set(4, 2); // LeakyReLU
        ncnn::Mat ap(1);
        ap[0] = 0.1f;
        pd.set(5, ap);
        ip->load_param(pd);

        std::vector<ncnn::Mat> weight(2);
        weight[0].create(nin * nout);
        weight[1].create(nout);
        unsigned int seed = 1234567u + s;
        for (int i = 0; i < nin * nout; i++) { seed = seed * 1103515245u + 12345u; weight[0][i] = ((int)(seed >> 8) % 2000 - 1000) / 1000.f; }
        for (int i = 0; i < nout; i++) { seed = seed * 1103515245u + 12345u; weight[1][i] = ((int)(seed >> 8) % 200 - 100) / 1000.f; }
        ncnn::ModelBinFromMatArray mb(weight.data());
        ip->load_model(mb);

        ncnn::Option opt;
        opt.num_threads = 1;
        opt.use_packing_layout = true;
        opt.lightmode = false;
        ip->create_pipeline(opt);

        ncnn::Mat bottom(nin);
        for (int i = 0; i < nin; i++) { seed = seed * 1103515245u + 12345u; bottom[i] = ((int)(seed >> 8) % 2000 - 1000) / 1000.f; }

        ncnn::Mat top;
        ip->forward(bottom, top, opt);
        uint64_t xo = 1469598103934665603ULL;
        float sumabs = 0.f;
        const float* tptr = (const float*)top;
        for (int i = 0; i < nout; i++)
        {
            float v = tptr[i];
            sumabs += fabsf(v);
            xo ^= d2u(v);
            xo *= 1099511628211ULL;
        }
        printf("SHAPE %d %d: nout=%d sumabs=%.9g xor=%016llx\n", nin, nout, nout, sumabs, (unsigned long long)xo);
        ip->destroy_pipeline(opt);
        delete ip;
    }
    return 0;
}
