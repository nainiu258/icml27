	.file	"baseline_zfh.cpp"
	.option nopic
	.attribute arch, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_v1p0_zicsr2p0_zifencei2p0_zmmul1p0_zaamo1p0_zalrsc1p0_zfh1p0_zfhmin1p0_zca1p0_zcd1p0_zve32f1p0_zve32x1p0_zve64d1p0_zve64f1p0_zve64x1p0_zvfh1p0_zvl128b1p0_zvl32b1p0_zvl64b1p0"
	.attribute unaligned_access, 0
	.attribute stack_align, 16
	.text
	.align	1
	.globl	_ZNK4ncnn18InstanceNorm_riscv21forward_inplace_fp16sERNS_3MatERKNS_6OptionE
	.type	_ZNK4ncnn18InstanceNorm_riscv21forward_inplace_fp16sERNS_3MatERKNS_6OptionE, @function
_ZNK4ncnn18InstanceNorm_riscv21forward_inplace_fp16sERNS_3MatERKNS_6OptionE:
.LFB2471:
	.cfi_startproc
	lw	a3,44(a1)
	lw	a4,48(a1)
	lw	a2,52(a1)
	lw	a5,24(a1)
	mulw	a4,a4,a3
	li	a3,1
	lw	t3,56(a1)
	mulw	a2,a2,a4
	beq	a5,a3,.L66
#APP
# 201 "results/raw/T04/build_tree/src/layer/riscv/riscv_usability.h" 1
	csrr a4, vlenb
# 0 "" 2
#NO_APP
	srliw	a3,a4,31
	addw	a4,a4,a3
	sraiw	a4,a4,1
	beq	a5,a4,.L67
.L52:
	li	a0,0
	ret
.L66:
	ble	t3,zero,.L52
	lui	a5,%hi(.LC0)
	flw	ft1,%lo(.LC0)(a5)
	fcvt.s.w	fa3,a2
	fmv.s.x	fa2,zero
	addi	sp,sp,-112
	.cfi_def_cfa_offset 112
	sd	ra,104(sp)
	.cfi_offset 1, -8
	vsetvli	t4,zero,e32,m1,ta,ma
	li	t1,0
.L18:
	ld	a5,64(a1)
	ld	a3,16(a1)
	ld	a4,0(a1)
	vmv.s.x	v1,zero
	mul	a5,a5,a3
	vmv1r.v	v2,v1
	mul	a5,a5,t1
	add	a4,a4,a5
	ble	a2,zero,.L4
	mv	a6,a4
	mv	a3,a2
.L5:
	vsetvli	a5,a3,e16,m4,ta,ma
	vle16.v	v4,0(a6)
	slli	a7,a5,1
	subw	a3,a3,a5
	add	a6,a6,a7
	vfwcvt.f.f.v	v8,v4
	vsetvli	zero,zero,e32,m8,ta,ma
	vfredusum.vs	v2,v8,v2
	bgt	a3,zero,.L5
	vfmv.f.s	fa5,v2
	mv	a6,a4
	fdiv.s	fa5,fa5,fa3
	mv	a3,a2
.L8:
	vsetvli	a5,a3,e16,m4,ta,ma
	vle16.v	v4,0(a6)
	slli	a7,a5,1
	subw	a3,a3,a5
	add	a6,a6,a7
	vfwcvt.f.f.v	v8,v4
	vsetvli	zero,zero,e32,m8,ta,ma
	vfsub.vf	v8,v8,fa5
	vfmul.vv	v8,v8,v8
	vfredosum.vs	v1,v8,v1
	bgt	a3,zero,.L8
.L7:
	vfmv.f.s	fa0,v1
	flw	fa4,212(a0)
	fdiv.s	fa0,fa0,fa3
	lw	a5,216(a0)
	fadd.s	fa4,fa0,fa4
	beq	a5,zero,.L9
	ld	a3,224(a0)
	ld	a5,312(a0)
	slli	a6,t1,2
	add	a3,a3,a6
	add	a5,a5,a6
	flw	ft0,0(a3)
	flw	fa1,0(a5)
	frflags	a3
	flt.s	a5,fa4,fa2
	fsflags	a3
	bne	a5,zero,.L47
	fsqrt.s	fa4,fa4
.L12:
	fdiv.s	fa4,ft0,fa4
	fnmsub.s	fa5,fa5,fa4,fa1
.L13:
	mv	a3,a2
	ble	a2,zero,.L20
.L17:
	vsetvli	a5,a3,e16,m4,ta,ma
	vle16.v	v4,0(a4)
	slli	a6,a5,1
	subw	a3,a3,a5
	vfwcvt.f.f.v	v8,v4
	vsetvli	zero,zero,e32,m8,ta,ma
	vfmul.vf	v8,v8,fa4
	vfadd.vf	v8,v8,fa5
	vsetvli	zero,zero,e16,m4,ta,ma
	vfncvt.f.f.w	v8,v8
	vse16.v	v8,0(a4)
	add	a4,a4,a6
	bgt	a3,zero,.L17
.L20:
	addi	t1,t1,1
	beq	t3,t1,.L68
	vsetvli	zero,t4,e32,m1,ta,ma
	j	.L18
.L68:
	ld	ra,104(sp)
	.cfi_remember_state
	.cfi_restore 1
	li	a0,0
	addi	sp,sp,112
	.cfi_def_cfa_offset 0
	jr	ra
.L9:
	.cfi_restore_state
	frflags	a3
	flt.s	a5,fa4,fa2
	fsflags	a3
	bne	a5,zero,.L48
	fsqrt.s	fa4,fa4
.L16:
	fneg.s	fa5,fa5
	fdiv.s	fa4,ft1,fa4
	fmul.s	fa5,fa5,fa4
	j	.L13
.L4:
	vfmv.f.s	fa5,v1
	fdiv.s	fa5,fa5,fa3
	j	.L7
.L67:
	.cfi_def_cfa_offset 0
	.cfi_restore 1
	ble	t3,zero,.L52
	lui	a4,%hi(.LC0)
	flw	fa4,%lo(.LC0)(a4)
	fcvt.s.w	fa3,a2
	vsetvli	a5,a5,e32,m2,ta,ma
	vmv.v.i	v8,0
	slli	t6,a5,2
	slli	t1,a5,1
	li	t5,0
	li	t4,0
	vsetvli	zero,zero,e16,m1,ta,ma
.L29:
	ld	a3,64(a1)
	ld	a6,16(a1)
	ld	a4,0(a1)
	vmv2r.v	v2,v8
	mul	a3,a3,a6
	vmv2r.v	v4,v8
	mul	a3,a3,t4
	add	a4,a4,a3
	ble	a2,zero,.L21
	mv	a6,a4
	mv	a7,a4
	li	a3,0
	j	.L22
.L65:
	vsetvli	zero,zero,e16,m1,ta,ma
.L22:
	vle16.v	v1,0(a7)
	addiw	a3,a3,1
	add	a7,a7,t1
	vfwcvt.f.f.v	v6,v1
	vsetvli	zero,zero,e32,m2,ta,ma
	vfadd.vv	v2,v6,v2
	bne	a2,a3,.L65
	vfdiv.vf	v6,v2,fa3
	li	a3,0
.L25:
	vsetvli	zero,zero,e16,m1,ta,ma
	vle16.v	v1,0(a6)
	addiw	a3,a3,1
	add	a6,a6,t1
	vfwcvt.f.f.v	v2,v1
	vsetvli	zero,zero,e32,m2,ta,ma
	vfsub.vv	v2,v2,v6
	vfmadd.vv	v2,v2,v4
	vmv2r.v	v4,v2
	bne	a2,a3,.L25
.L24:
	vfdiv.vf	v4,v4,fa3
	flw	fa5,212(a0)
	lw	a3,216(a0)
	vfadd.vf	v4,v4,fa5
	beq	a3,zero,.L26
	vfsqrt.v	v4,v4
	ld	a6,224(a0)
	ld	a3,312(a0)
	add	a6,a6,t5
	vle32.v	v10,0(a6)
	add	a3,a3,t5
	vle32.v	v2,0(a3)
	li	a3,0
	vfdiv.vv	v4,v10,v4
	vmv2r.v	v10,v4
	vfnmsub.vv	v10,v6,v2
	ble	a2,zero,.L69
.L57:
	vsetvli	zero,zero,e16,m1,ta,ma
.L30:
	vle16.v	v1,0(a4)
	addiw	a3,a3,1
	vfwcvt.f.f.v	v2,v1
	vsetvli	zero,zero,e32,m2,ta,ma
	vfmadd.vv	v2,v4,v10
	vsetvli	zero,zero,e16,m1,ta,ma
	vfncvt.f.f.w	v2,v2
	vse16.v	v2,0(a4)
	add	a4,a4,t1
	bne	a2,a3,.L30
	addi	t4,t4,1
	add	t5,t5,t6
	bne	t3,t4,.L29
	j	.L52
.L26:
	vfsqrt.v	v4,v4
	li	a3,0
	vfrdiv.vf	v4,v4,fa4
	vfmul.vv	v10,v4,v6
	vfsgnjn.vv	v10,v10,v10
	bgt	a2,zero,.L57
.L69:
	addi	t4,t4,1
	vsetvli	zero,zero,e16,m1,ta,ma
	add	t5,t5,t6
	bne	t3,t4,.L29
	j	.L52
.L21:
	vsetvli	zero,zero,e32,m2,ta,ma
	vfdiv.vf	v6,v8,fa3
	j	.L24
.L47:
	.cfi_def_cfa_offset 112
	.cfi_offset 1, -8
	fmv.s	fa0,fa4
	sd	a0,88(sp)
	sd	a1,80(sp)
	fsw	fa3,72(sp)
	sd	a2,64(sp)
	sd	t1,56(sp)
	sd	a4,48(sp)
	fsw	fa1,40(sp)
	fsw	ft0,32(sp)
	sd	t3,24(sp)
	fsw	fa5,20(sp)
	sd	t4,8(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	fmv.s	fa4,fa0
	ld	a0,88(sp)
	ld	a1,80(sp)
	flw	ft1,%lo(.LC0)(a5)
	fmv.s.x	fa2,zero
	flw	fa3,72(sp)
	ld	a2,64(sp)
	ld	t1,56(sp)
	ld	a4,48(sp)
	flw	fa1,40(sp)
	flw	ft0,32(sp)
	ld	t3,24(sp)
	flw	fa5,20(sp)
	ld	t4,8(sp)
	j	.L12
.L48:
	fmv.s	fa0,fa4
	sd	a0,72(sp)
	sd	a1,64(sp)
	fsw	fa3,56(sp)
	sd	a2,48(sp)
	sd	t1,40(sp)
	sd	a4,32(sp)
	sd	t3,24(sp)
	fsw	fa5,20(sp)
	sd	t4,8(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	fmv.s	fa4,fa0
	ld	a0,72(sp)
	ld	a1,64(sp)
	flw	ft1,%lo(.LC0)(a5)
	fmv.s.x	fa2,zero
	flw	fa3,56(sp)
	ld	a2,48(sp)
	ld	t1,40(sp)
	ld	a4,32(sp)
	ld	t3,24(sp)
	flw	fa5,20(sp)
	ld	t4,8(sp)
	j	.L16
	.cfi_endproc
.LFE2471:
	.size	_ZNK4ncnn18InstanceNorm_riscv21forward_inplace_fp16sERNS_3MatERKNS_6OptionE, .-_ZNK4ncnn18InstanceNorm_riscv21forward_inplace_fp16sERNS_3MatERKNS_6OptionE
	.align	1
	.globl	_ZNK4ncnn18InstanceNorm_riscv22forward_inplace_fp16saERNS_3MatERKNS_6OptionE
	.type	_ZNK4ncnn18InstanceNorm_riscv22forward_inplace_fp16saERNS_3MatERKNS_6OptionE, @function
_ZNK4ncnn18InstanceNorm_riscv22forward_inplace_fp16saERNS_3MatERKNS_6OptionE:
.LFB2472:
	.cfi_startproc
	lw	a3,44(a1)
	lw	a4,48(a1)
	lw	a2,52(a1)
	lw	a5,24(a1)
	mulw	a4,a4,a3
	li	a3,1
	lw	t3,56(a1)
	mulw	a2,a2,a4
	beq	a5,a3,.L134
#APP
# 201 "results/raw/T04/build_tree/src/layer/riscv/riscv_usability.h" 1
	csrr a4, vlenb
# 0 "" 2
#NO_APP
	srliw	a3,a4,31
	addw	a4,a4,a3
	sraiw	a4,a4,1
	beq	a5,a4,.L135
.L121:
	li	a0,0
	ret
.L134:
	ble	t3,zero,.L121
	lui	a5,%hi(.LC0)
	flw	ft0,%lo(.LC0)(a5)
	fcvt.h.w	fa3,a2
	fmv.s.x	fa2,zero
	addi	sp,sp,-112
	.cfi_def_cfa_offset 112
	sd	ra,104(sp)
	.cfi_offset 1, -8
	vsetvli	t4,zero,e16,mf2,ta,ma
	li	t1,0
.L87:
	ld	a5,64(a1)
	ld	a3,16(a1)
	ld	a4,0(a1)
	vmv.s.x	v1,zero
	mul	a5,a5,a3
	vmv1r.v	v2,v1
	mul	a5,a5,t1
	add	a4,a4,a5
	ble	a2,zero,.L73
	mv	a6,a4
	mv	a3,a2
.L74:
	vsetvli	a5,a3,e16,m8,ta,ma
	vle16.v	v8,0(a6)
	slli	a7,a5,1
	subw	a3,a3,a5
	add	a6,a6,a7
	vfredusum.vs	v2,v8,v2
	bgt	a3,zero,.L74
	vfmv.f.s	fa5,v2
	mv	a6,a4
	fdiv.h	fa5,fa5,fa3
	mv	a3,a2
.L77:
	vsetvli	a5,a3,e16,m8,ta,ma
	vle16.v	v8,0(a6)
	slli	a7,a5,1
	subw	a3,a3,a5
	add	a6,a6,a7
	vfsub.vf	v8,v8,fa5
	vfmul.vv	v8,v8,v8
	vfredosum.vs	v1,v8,v1
	bgt	a3,zero,.L77
.L76:
	vfmv.f.s	fa0,v1
	flw	fa4,212(a0)
	fdiv.h	fa0,fa0,fa3
	lw	a5,216(a0)
	fcvt.s.h	fa0,fa0
	fadd.s	fa0,fa0,fa4
	beq	a5,zero,.L78
	ld	a3,224(a0)
	ld	a5,312(a0)
	slli	a6,t1,2
	add	a3,a3,a6
	add	a5,a5,a6
	flw	fa4,0(a3)
	flw	fa1,0(a5)
	frflags	a3
	flt.s	a5,fa0,fa2
	fsflags	a3
	bne	a5,zero,.L116
	fsqrt.s	fa0,fa0
.L81:
	fneg.h	fa5,fa5
	fdiv.s	fa4,fa4,fa0
	fcvt.h.s	fa4,fa4
	fmul.h	fa5,fa5,fa4
	fcvt.s.h	fa5,fa5
	fadd.s	fa5,fa5,fa1
	fcvt.h.s	fa5,fa5
.L82:
	mv	a3,a2
	ble	a2,zero,.L89
.L86:
	vsetvli	a5,a3,e8,m2,ta,ma
	vsetvli	zero,a5,e16,m8,ta,ma
	vle16.v	v8,0(a4)
	slli	a6,a5,1
	subw	a3,a3,a5
	vfmul.vf	v8,v8,fa4
	vfadd.vf	v8,v8,fa5
	vse16.v	v8,0(a4)
	add	a4,a4,a6
	bgt	a3,zero,.L86
.L89:
	addi	t1,t1,1
	beq	t3,t1,.L136
	vsetvli	zero,t4,e16,m1,ta,ma
	j	.L87
.L136:
	ld	ra,104(sp)
	.cfi_remember_state
	.cfi_restore 1
	li	a0,0
	addi	sp,sp,112
	.cfi_def_cfa_offset 0
	jr	ra
.L78:
	.cfi_restore_state
	frflags	a3
	flt.s	a5,fa0,fa2
	fsflags	a3
	bne	a5,zero,.L117
	fsqrt.s	fa0,fa0
.L85:
	fneg.h	fa5,fa5
	fdiv.s	fa0,ft0,fa0
	fcvt.h.s	fa4,fa0
	fmul.h	fa5,fa5,fa4
	j	.L82
.L73:
	vfmv.f.s	fa5,v1
	fdiv.h	fa5,fa5,fa3
	j	.L76
.L135:
	.cfi_def_cfa_offset 0
	.cfi_restore 1
	ble	t3,zero,.L121
	vsetvli	a5,a5,e16,m1,ta,ma
	lui	a4,%hi(.LC1)
	flh	fa4,%lo(.LC1)(a4)
	vmv.v.i	v5,0
	fcvt.h.w	fa3,a2
	slli	t6,a5,2
	slli	t1,a5,1
	li	t5,0
	li	t4,0
.L98:
	ld	a3,64(a1)
	ld	a6,16(a1)
	ld	a4,0(a1)
	vmv1r.v	v1,v5
	mul	a3,a3,a6
	vmv1r.v	v2,v5
	mul	a3,a3,t4
	add	a4,a4,a3
	ble	a2,zero,.L90
	mv	a6,a4
	mv	a7,a4
	li	a3,0
.L91:
	vle16.v	v3,0(a7)
	addiw	a3,a3,1
	add	a7,a7,t1
	vfadd.vv	v1,v3,v1
	bne	a2,a3,.L91
	vfdiv.vf	v3,v1,fa3
	li	a3,0
.L94:
	vle16.v	v1,0(a6)
	addiw	a3,a3,1
	add	a6,a6,t1
	vfsub.vv	v1,v1,v3
	vfmadd.vv	v1,v1,v2
	vmv1r.v	v2,v1
	bne	a2,a3,.L94
.L93:
	lw	a3,216(a0)
	vfdiv.vf	v2,v2,fa3
	flw	fa5,212(a0)
	beq	a3,zero,.L95
	fcvt.h.s	fa5,fa5
	ld	a6,224(a0)
	ld	a3,312(a0)
	vfadd.vf	v2,v2,fa5
	add	a6,a6,t5
	vle32.v	v8,0(a6)
	add	a3,a3,t5
	vfsqrt.v	v2,v2
	vle32.v	v6,0(a3)
	vfncvt.f.f.w	v8,v8
	vfncvt.f.f.w	v6,v6
	vfdiv.vv	v2,v8,v2
	vmv1r.v	v4,v2
	vfnmsub.vv	v4,v3,v6
.L96:
	li	a3,0
	ble	a2,zero,.L100
.L99:
	vle16.v	v1,0(a4)
	addiw	a3,a3,1
	vfmadd.vv	v1,v2,v4
	vse16.v	v1,0(a4)
	add	a4,a4,t1
	bne	a2,a3,.L99
.L100:
	addi	t4,t4,1
	add	t5,t5,t6
	bne	t3,t4,.L98
	j	.L121
.L95:
	fcvt.h.s	fa5,fa5
	vfadd.vf	v2,v2,fa5
	vfsqrt.v	v2,v2
	vfrdiv.vf	v2,v2,fa4
	vfmul.vv	v4,v2,v3
	vfsgnjn.vv	v4,v4,v4
	j	.L96
.L90:
	vfdiv.vf	v3,v5,fa3
	j	.L93
.L116:
	.cfi_def_cfa_offset 112
	.cfi_offset 1, -8
	sd	a0,88(sp)
	sd	a1,80(sp)
	fsh	fa3,72(sp)
	sd	a2,64(sp)
	sd	t1,56(sp)
	sd	a4,48(sp)
	fsw	fa1,40(sp)
	fsw	fa4,32(sp)
	sd	t3,24(sp)
	fsh	fa5,22(sp)
	sd	t4,8(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	ld	a0,88(sp)
	ld	a1,80(sp)
	flw	ft0,%lo(.LC0)(a5)
	fmv.s.x	fa2,zero
	flh	fa3,72(sp)
	ld	a2,64(sp)
	ld	t1,56(sp)
	ld	a4,48(sp)
	flw	fa1,40(sp)
	flw	fa4,32(sp)
	ld	t3,24(sp)
	flh	fa5,22(sp)
	ld	t4,8(sp)
	j	.L81
.L117:
	sd	a0,72(sp)
	sd	a1,64(sp)
	fsh	fa3,56(sp)
	sd	a2,48(sp)
	sd	t1,40(sp)
	sd	a4,32(sp)
	sd	t3,24(sp)
	fsh	fa5,22(sp)
	sd	t4,8(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	ld	a0,72(sp)
	ld	a1,64(sp)
	flw	ft0,%lo(.LC0)(a5)
	fmv.s.x	fa2,zero
	flh	fa3,56(sp)
	ld	a2,48(sp)
	ld	t1,40(sp)
	ld	a4,32(sp)
	ld	t3,24(sp)
	flh	fa5,22(sp)
	ld	t4,8(sp)
	j	.L85
	.cfi_endproc
.LFE2472:
	.size	_ZNK4ncnn18InstanceNorm_riscv22forward_inplace_fp16saERNS_3MatERKNS_6OptionE, .-_ZNK4ncnn18InstanceNorm_riscv22forward_inplace_fp16saERNS_3MatERKNS_6OptionE
	.section	.srodata.cst4,"aM",@progbits,4
	.align	2
.LC0:
	.word	1065353216
	.section	.srodata.cst2,"aM",@progbits,2
	.align	1
.LC1:
	.half	15360
	.ident	"GCC: () 15.1.0"
	.section	.note.GNU-stack,"",@progbits
