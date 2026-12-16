#include <stdio.h>
#include "platform.h"
#include "layer.h"
#include "layer/innerproduct.h"
#include "mat.h"
using namespace ncnn;
int main() {
    printf("sizeof Layer=%d InnerProduct=%d Mat=%d Option=%d offset_nout=%d offset_wd=%d\n",
      (int)sizeof(Layer), (int)sizeof(InnerProduct), (int)sizeof(Mat), (int)sizeof(Option),
      (int)((char*)&((InnerProduct*)0)->num_output - (char*)0),
      (int)((char*)&((InnerProduct*)0)->weight_data - (char*)0)); fflush(stdout);
    Layer* op = create_layer("InnerProduct");
    InnerProduct* ip = (InnerProduct*)op;
    ip->num_output = 16;
    ip->bias_term = 1;
    ip->weight_data_size = 256;
    ip->activation_type = 0;
    printf("set fields ok\n"); fflush(stdout);
    ip->weight_data.create(256);
    printf("wd=%p total=%d\n", (void*)ip->weight_data.data, (int)ip->weight_data.total()); fflush(stdout);
    ip->bias_data.create(16);
    printf("bd ok\n"); fflush(stdout);
    return 0;
}
