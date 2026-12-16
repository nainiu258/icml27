	.file	"probe.cpp"
	.option nopic
	.attribute arch, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_v1p0_zicsr2p0_zifencei2p0_zmmul1p0_zaamo1p0_zalrsc1p0_zca1p0_zcd1p0_zve32f1p0_zve32x1p0_zve64d1p0_zve64f1p0_zve64x1p0_zvl128b1p0_zvl32b1p0_zvl64b1p0"
	.attribute unaligned_access, 0
	.attribute stack_align, 16
	.text
	.align	1
	.globl	probe_create
	.variant_cc	probe_create
	.type	probe_create, @function
probe_create:
.LFB0:
	.cfi_startproc
	vsetvli	zero,a1,e32,m1,ta,ma
	vle32.v	v16,0(a0)
	vmv1r.v	v8,v16
	vmv1r.v	v9,v16
	vmv1r.v	v10,v16
	vmv1r.v	v11,v16
	vmv1r.v	v12,v16
	vmv1r.v	v13,v16
	vmv1r.v	v14,v16
	vmv1r.v	v15,v16
	ret
	.cfi_endproc
.LFE0:
	.size	probe_create, .-probe_create
	.ident	"GCC: () 15.1.0"
	.section	.note.GNU-stack,"",@progbits
