	.file	"instancenorm_riscv_zfh.cpp"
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
	lw	a6,52(a1)
	lw	a5,24(a1)
	mulw	a4,a4,a3
	li	a3,1
	lw	t3,56(a1)
	mulw	a6,a6,a4
	beq	a5,a3,.L74
#APP
# 201 "results/raw/T04/build_tree/src/layer/riscv/riscv_usability.h" 1
	csrr a4, vlenb
# 0 "" 2
#NO_APP
	srliw	a3,a4,31
	addw	a4,a4,a3
	sraiw	a4,a4,1
	beq	a5,a4,.L75
.L60:
	li	a0,0
	ret
.L74:
	ble	t3,zero,.L60
	lui	a5,%hi(.LC0)
	fcvt.s.w	fa3,a6
	fmv.s.x	fa2,zero
	flw	ft1,%lo(.LC0)(a5)
	addi	sp,sp,-128
	.cfi_def_cfa_offset 128
	vsetvli	a5,zero,e8,m2,ta,ma
	sd	ra,120(sp)
	.cfi_offset 1, -8
	sext.w	a4,a5
	slli	t1,a5,1
	vsetvli	t5,zero,e32,m1,ta,ma
	li	t4,0
.L21:
	ld	a7,16(a1)
	ld	a2,64(a1)
	ld	a3,0(a1)
	vmv.s.x	v1,zero
	mul	a2,a2,a7
	vmv1r.v	v2,v1
	mul	a2,a2,t4
	add	a3,a3,a2
	mv	a7,a3
	mv	a2,a6
	blt	a6,a4,.L4
.L5:
	vsetvli	zero,a5,e16,m4,ta,ma
	vle16.v	v4,0(a7)
	subw	a2,a2,a4
	add	a7,a7,t1
	vfwcvt.f.f.v	v8,v4
	vsetvli	zero,zero,e32,m8,ta,ma
	vfredusum.vs	v2,v8,v2
	bge	a2,a4,.L5
	beq	a2,zero,.L6
.L34:
	vsetvli	zero,a2,e16,m4,ta,ma
	vle16.v	v4,0(a7)
	vfwcvt.f.f.v	v8,v4
	vsetvli	zero,zero,e32,m8,ta,ma
	vfredusum.vs	v8,v8,v2
	vfmv.f.s	fa5,v8
	fdiv.s	fa5,fa5,fa3
	blt	a6,a4,.L37
.L36:
	mv	a7,a3
	mv	a2,a6
.L8:
	vsetvli	zero,a5,e16,m4,ta,ma
	vle16.v	v4,0(a7)
	subw	a2,a2,a4
	add	a7,a7,t1
	vfwcvt.f.f.v	v8,v4
	vsetvli	zero,zero,e32,m8,ta,ma
	vfsub.vf	v8,v8,fa5
	vfmul.vv	v8,v8,v8
	vfredosum.vs	v1,v8,v1
	bge	a2,a4,.L8
.L7:
	ble	a2,zero,.L63
	vsetvli	zero,a2,e16,m4,ta,ma
	vle16.v	v4,0(a7)
	vfwcvt.f.f.v	v8,v4
	vsetvli	zero,zero,e32,m8,ta,ma
	vfsub.vf	v8,v8,fa5
	vfmul.vv	v8,v8,v8
	vfredosum.vs	v1,v8,v1
.L63:
	vfmv.f.s	fa0,v1
.L9:
	fdiv.s	fa0,fa0,fa3
	flw	fa4,212(a0)
	lw	a2,216(a0)
	fadd.s	fa4,fa0,fa4
	beq	a2,zero,.L10
	ld	a7,224(a0)
	ld	a2,312(a0)
	slli	t6,t4,2
	add	a7,a7,t6
	add	a2,a2,t6
	flw	ft0,0(a7)
	flw	fa1,0(a2)
	frflags	a7
	flt.s	a2,fa4,fa2
	fsflags	a7
	bne	a2,zero,.L54
	fsqrt.s	fa4,fa4
.L13:
	fdiv.s	fa4,ft0,fa4
	fnmsub.s	fa5,fa4,fa5,fa1
.L14:
	mv	a2,a6
	blt	a6,a4,.L18
	vsetvli	zero,a5,e16,m4,ta,ma
.L19:
	vle16.v	v4,0(a3)
	subw	a2,a2,a4
	vfwcvt.f.f.v	v8,v4
	vsetvli	zero,zero,e32,m8,ta,ma
	vfmul.vf	v8,v8,fa4
	vfadd.vf	v8,v8,fa5
	vsetvli	zero,zero,e16,m4,ta,ma
	vfncvt.f.f.w	v8,v8
	vse16.v	v8,0(a3)
	add	a3,a3,t1
	bge	a2,a4,.L19
.L18:
	ble	a2,zero,.L20
	vsetvli	zero,a2,e16,m4,ta,ma
	vle16.v	v4,0(a3)
	vfwcvt.f.f.v	v8,v4
	vsetvli	zero,zero,e32,m8,ta,ma
	vfmul.vf	v8,v8,fa4
	vfadd.vf	v8,v8,fa5
	vsetvli	zero,zero,e16,m4,ta,ma
	vfncvt.f.f.w	v8,v8
	vse16.v	v8,0(a3)
.L20:
	addi	t4,t4,1
	beq	t3,t4,.L76
	vsetvli	zero,t5,e32,m1,ta,ma
	j	.L21
.L76:
	ld	ra,120(sp)
	.cfi_remember_state
	.cfi_restore 1
	li	a0,0
	addi	sp,sp,128
	.cfi_def_cfa_offset 0
	jr	ra
.L10:
	.cfi_restore_state
	frflags	a7
	flt.s	a2,fa4,fa2
	fsflags	a7
	bne	a2,zero,.L55
	fsqrt.s	fa4,fa4
.L17:
	fneg.s	fa5,fa5
	fdiv.s	fa4,ft1,fa4
	fmul.s	fa5,fa5,fa4
	j	.L14
.L6:
	vfmv.f.s	fa5,v2
	fdiv.s	fa5,fa5,fa3
	j	.L36
.L4:
	bgt	a6,zero,.L34
	vfmv.f.s	fa0,v1
	fdiv.s	fa5,fa0,fa3
	j	.L9
.L75:
	.cfi_def_cfa_offset 0
	.cfi_restore 1
	ble	t3,zero,.L60
	lui	a4,%hi(.LC0)
	flw	fa4,%lo(.LC0)(a4)
	fcvt.s.w	fa3,a6
	vsetvli	a5,a5,e32,m2,ta,ma
	vmv.v.i	v8,0
	slli	t6,a5,2
	slli	t1,a5,1
	li	t5,0
	li	t4,0
	vsetvli	zero,zero,e16,m1,ta,ma
.L31:
	ld	a3,64(a1)
	ld	a2,16(a1)
	ld	a4,0(a1)
	vmv2r.v	v2,v8
	mul	a3,a3,a2
	vmv2r.v	v4,v8
	mul	a3,a3,t4
	add	a4,a4,a3
	ble	a6,zero,.L23
	mv	a2,a4
	mv	a7,a4
	li	a3,0
	j	.L24
.L73:
	vsetvli	zero,a5,e16,m1,ta,ma
.L24:
	vle16.v	v1,0(a7)
	addiw	a3,a3,1
	add	a7,a7,t1
	vfwcvt.f.f.v	v6,v1
	vsetvli	zero,zero,e32,m2,ta,ma
	vfadd.vv	v2,v6,v2
	bne	a6,a3,.L73
	vfdiv.vf	v6,v2,fa3
	li	a3,0
.L27:
	vsetvli	zero,zero,e16,m1,ta,ma
	vle16.v	v1,0(a2)
	addiw	a3,a3,1
	add	a2,a2,t1
	vfwcvt.f.f.v	v2,v1
	vsetvli	zero,zero,e32,m2,ta,ma
	vfsub.vv	v2,v2,v6
	vfmadd.vv	v2,v2,v4
	vmv2r.v	v4,v2
	bne	a6,a3,.L27
.L26:
	vfdiv.vf	v4,v4,fa3
	flw	fa5,212(a0)
	lw	a3,216(a0)
	vfadd.vf	v4,v4,fa5
	beq	a3,zero,.L28
	vfsqrt.v	v4,v4
	ld	a2,224(a0)
	ld	a3,312(a0)
	add	a2,a2,t5
	vle32.v	v10,0(a2)
	add	a3,a3,t5
	vle32.v	v2,0(a3)
	li	a3,0
	vfdiv.vv	v4,v10,v4
	vmv2r.v	v10,v4
	vfnmsub.vv	v10,v6,v2
	ble	a6,zero,.L77
.L65:
	vsetvli	zero,zero,e16,m1,ta,ma
.L32:
	vle16.v	v1,0(a4)
	addiw	a3,a3,1
	vfwcvt.f.f.v	v2,v1
	vsetvli	zero,zero,e32,m2,ta,ma
	vfmadd.vv	v2,v4,v10
	vsetvli	zero,zero,e16,m1,ta,ma
	vfncvt.f.f.w	v2,v2
	vse16.v	v2,0(a4)
	add	a4,a4,t1
	bne	a6,a3,.L32
	addi	t4,t4,1
	add	t5,t5,t6
	bne	t3,t4,.L31
	j	.L60
.L28:
	vfsqrt.v	v4,v4
	li	a3,0
	vfrdiv.vf	v4,v4,fa4
	vfmul.vv	v10,v4,v6
	vfsgnjn.vv	v10,v10,v10
	bgt	a6,zero,.L65
.L77:
	addi	t4,t4,1
	vsetvli	zero,zero,e16,m1,ta,ma
	add	t5,t5,t6
	bne	t3,t4,.L31
	j	.L60
.L23:
	vsetvli	zero,zero,e32,m2,ta,ma
	vfdiv.vf	v6,v8,fa3
	j	.L26
.L37:
	.cfi_def_cfa_offset 128
	.cfi_offset 1, -8
	mv	a7,a3
	mv	a2,a6
	j	.L7
.L54:
	fmv.s	fa0,fa4
	sd	a0,104(sp)
	sd	a1,96(sp)
	sd	t1,88(sp)
	fsw	fa3,80(sp)
	sd	a6,72(sp)
	sd	a4,64(sp)
	sd	t4,56(sp)
	sd	a3,48(sp)
	fsw	fa1,40(sp)
	fsw	ft0,32(sp)
	sd	a5,24(sp)
	sd	t3,16(sp)
	fsw	fa5,12(sp)
	sd	t5,0(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	flw	ft1,%lo(.LC0)(a5)
	fmv.s	fa4,fa0
	ld	a0,104(sp)
	ld	a1,96(sp)
	fmv.s.x	fa2,zero
	ld	t1,88(sp)
	flw	fa3,80(sp)
	ld	a6,72(sp)
	ld	a4,64(sp)
	ld	t4,56(sp)
	ld	a3,48(sp)
	flw	fa1,40(sp)
	flw	ft0,32(sp)
	ld	a5,24(sp)
	ld	t3,16(sp)
	flw	fa5,12(sp)
	ld	t5,0(sp)
	j	.L13
.L55:
	fmv.s	fa0,fa4
	sd	a0,88(sp)
	sd	a1,80(sp)
	sd	t1,72(sp)
	fsw	fa3,64(sp)
	sd	a6,56(sp)
	sd	a4,48(sp)
	sd	t4,40(sp)
	sd	a3,32(sp)
	sd	a5,24(sp)
	sd	t3,16(sp)
	fsw	fa5,12(sp)
	sd	t5,0(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	flw	ft1,%lo(.LC0)(a5)
	fmv.s	fa4,fa0
	ld	a0,88(sp)
	ld	a1,80(sp)
	fmv.s.x	fa2,zero
	ld	t1,72(sp)
	flw	fa3,64(sp)
	ld	a6,56(sp)
	ld	a4,48(sp)
	ld	t4,40(sp)
	ld	a3,32(sp)
	ld	a5,24(sp)
	ld	t3,16(sp)
	flw	fa5,12(sp)
	ld	t5,0(sp)
	j	.L17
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
	lw	t1,52(a1)
	lw	a5,24(a1)
	mulw	a4,a4,a3
	addi	sp,sp,-160
	.cfi_def_cfa_offset 160
	sd	ra,152(sp)
	li	a3,1
	lw	t4,56(a1)
	mulw	t1,t1,a4
	.cfi_offset 1, -8
	beq	a5,a3,.L166
#APP
# 201 "results/raw/T04/build_tree/src/layer/riscv/riscv_usability.h" 1
	csrr a4, vlenb
# 0 "" 2
#NO_APP
	srliw	a3,a4,31
	addw	a4,a4,a3
	sraiw	a4,a4,1
	beq	a5,a4,.L167
.L151:
	ld	ra,152(sp)
	.cfi_remember_state
	.cfi_restore 1
	li	a0,0
	addi	sp,sp,160
	.cfi_def_cfa_offset 0
	jr	ra
.L166:
	.cfi_restore_state
	ble	t4,zero,.L151
	lui	a5,%hi(.LC0)
	flw	ft0,%lo(.LC0)(a5)
	fcvt.h.w	fa3,t1
	vsetvli	a5,zero,e8,m4,ta,ma
	vsetvli	a2,zero,e8,m2,ta,ma
	sd	s0,144(sp)
	sext.w	a3,a5
	slli	t5,a5,1
	sext.w	t3,a2
	vsetvli	t6,zero,e16,mf2,ta,ma
	.cfi_offset 8, -16
	li	s0,0
.L98:
	ld	a7,16(a1)
	ld	a6,64(a1)
	ld	a4,0(a1)
	vmv.s.x	v1,zero
	mul	a6,a6,a7
	vmv1r.v	v2,v1
	mul	a6,a6,s0
	add	a4,a4,a6
	mv	a7,a4
	mv	a6,t1
	blt	t1,a3,.L81
	vsetvli	zero,a5,e16,m8,ta,ma
.L82:
	vle16.v	v8,0(a7)
	subw	a6,a6,a3
	add	a7,a7,t5
	vfredusum.vs	v2,v8,v2
	bge	a6,a3,.L82
	beq	a6,zero,.L83
.L120:
	vsetvli	zero,a6,e16,m8,ta,ma
	vle16.v	v8,0(a7)
	vfredusum.vs	v8,v8,v2
	vfmv.f.s	fa5,v8
	fdiv.h	fa5,fa5,fa3
	blt	t1,a3,.L123
	vsetvli	zero,a5,e16,m8,ta,ma
.L122:
	mv	a7,a4
	mv	a6,t1
.L85:
	vle16.v	v8,0(a7)
	subw	a6,a6,a3
	add	a7,a7,t5
	vfsub.vf	v8,v8,fa5
	vfmul.vv	v8,v8,v8
	vfredosum.vs	v1,v8,v1
	bge	a6,a3,.L85
.L84:
	ble	a6,zero,.L153
	vsetvli	zero,a6,e16,m8,ta,ma
	vle16.v	v8,0(a7)
	vfsub.vf	v8,v8,fa5
	vfmul.vv	v8,v8,v8
	vfredosum.vs	v1,v8,v1
.L153:
	vfmv.f.s	fa0,v1
.L86:
	fdiv.h	fa0,fa0,fa3
	flw	fa4,212(a0)
	lw	a6,216(a0)
	fcvt.s.h	fa0,fa0
	fadd.s	fa0,fa0,fa4
	beq	a6,zero,.L87
	ld	a7,224(a0)
	ld	a6,312(a0)
	slli	t0,s0,2
	add	a7,a7,t0
	add	a6,a6,t0
	flw	fa4,0(a7)
	flw	fa2,0(a6)
	fmv.s.x	fa1,zero
	frflags	a7
	flt.s	a6,fa0,fa1
	fsflags	a7
	bne	a6,zero,.L147
	fsqrt.s	fa0,fa0
.L90:
	fneg.h	fa5,fa5
	fdiv.s	fa4,fa4,fa0
	fcvt.h.s	fa4,fa4
	fmul.h	fa5,fa5,fa4
	fcvt.s.h	fa5,fa5
	fadd.s	fa5,fa5,fa2
	fcvt.h.s	fa5,fa5
	blt	t1,t3,.L124
.L169:
	slli	a7,a2,1
	mv	a6,t1
	vsetvli	zero,a2,e16,m8,ta,ma
.L96:
	vle16.v	v8,0(a4)
	subw	a6,a6,t3
	vfmul.vf	v8,v8,fa4
	vfadd.vf	v8,v8,fa5
	vse16.v	v8,0(a4)
	add	a4,a4,a7
	bge	a6,t3,.L96
.L95:
	ble	a6,zero,.L97
	vsetvli	a6,a6,e8,m2,ta,ma
	vsetvli	zero,a6,e16,m8,ta,ma
	vle16.v	v8,0(a4)
	vfmul.vf	v8,v8,fa4
	vfadd.vf	v8,v8,fa5
	vse16.v	v8,0(a4)
.L97:
	addi	s0,s0,1
	beq	t4,s0,.L168
	vsetvli	zero,t6,e16,m1,ta,ma
	j	.L98
.L87:
	fmv.s.x	fa4,zero
	frflags	a7
	flt.s	a6,fa0,fa4
	fsflags	a7
	bne	a6,zero,.L148
	fsqrt.s	fa0,fa0
.L94:
	fneg.h	fa5,fa5
	fdiv.s	fa0,ft0,fa0
	fcvt.h.s	fa4,fa0
	fmul.h	fa5,fa5,fa4
	bge	t1,t3,.L169
.L124:
	mv	a6,t1
	j	.L95
.L83:
	vfmv.f.s	fa5,v2
	fdiv.h	fa5,fa5,fa3
	j	.L122
.L168:
	ld	s0,144(sp)
	.cfi_remember_state
	.cfi_restore 8
	ld	ra,152(sp)
	.cfi_restore 1
	li	a0,0
	addi	sp,sp,160
	.cfi_def_cfa_offset 0
	jr	ra
.L81:
	.cfi_restore_state
	bgt	t1,zero,.L120
	vfmv.f.s	fa0,v1
	fdiv.h	fa5,fa0,fa3
	j	.L86
.L167:
	.cfi_restore 8
	ble	t4,zero,.L151
	addiw	a2,t1,-4
	vsetvli	a5,a5,e8,mf2,ta,ma
	sd	s0,144(sp)
	sd	s2,128(sp)
	andi	a2,a2,-4
	sd	s1,136(sp)
	.cfi_offset 8, -16
	.cfi_offset 18, -32
	.cfi_offset 9, -24
	li	a4,3
	addiw	a2,a2,4
	slli	s2,a5,2
	slli	a7,a5,3
	slli	t5,a5,1
	li	s0,0
	ble	t1,a4,.L101
	sext.w	s0,a2
.L101:
	mul	a4,s0,a5
	lui	a6,%hi(.LC1)
	vsetvli	zero,a5,e16,m1,ta,ma
	flh	fa4,%lo(.LC1)(a6)
	fcvt.h.w	fa3,t1
	vmv.v.i	v20,0
	li	t0,0
	li	t6,0
	li	t2,3
	slli	s1,a4,1
.L117:
	ld	t3,16(a1)
	ld	a6,64(a1)
	ld	a4,0(a1)
	vmv1r.v	v21,v20
	mul	a6,a6,t3
	vmv1r.v	v1,v20
	mul	a6,a6,t6
	add	t3,a4,a6
	ble	t1,t2,.L102
	mv	a6,t3
	li	a4,0
.L103:
	vsetvli	a3,zero,e16,m4,ta,ma
	vle16.v	v4,0(a6)
	vsetvli	zero,a5,e16,m1,ta,ma
	addiw	a4,a4,4
	add	a6,a6,a7
	vfadd.vv	v1,v1,v4
	vfadd.vv	v1,v1,v5
	vfadd.vv	v1,v1,v6
	vfadd.vv	v1,v1,v7
	bne	a4,a2,.L103
	mv	a6,a2
	ble	t1,a2,.L170
.L105:
	mul	a4,a6,t5
	add	a4,t3,a4
.L108:
	vle16.v	v2,0(a4)
	addiw	a6,a6,1
	add	a4,a4,t5
	vfadd.vv	v1,v2,v1
	bgt	t1,a6,.L108
	vfdiv.vf	v1,v1,fa3
	ble	t1,t2,.L127
.L107:
	mv	a6,t3
	li	a4,0
.L110:
	vsetvli	a3,zero,e16,m4,ta,ma
	vle16.v	v8,0(a6)
	vsetvli	zero,a5,e16,m1,ta,ma
	addiw	a4,a4,4
	add	a6,a6,a7
	vfsub.vv	v4,v8,v1
	vfsub.vv	v3,v9,v1
	vfsub.vv	v2,v10,v1
	vfsub.vv	v5,v11,v1
	vfmadd.vv	v4,v4,v21
	vfmadd.vv	v3,v3,v4
	vfmadd.vv	v2,v2,v3
	vfmadd.vv	v5,v5,v2
	vmv1r.v	v21,v5
	bne	a4,a2,.L110
	mv	a6,a2
	ble	t1,a2,.L106
.L109:
	mul	a4,a6,t5
	add	a4,t3,a4
.L111:
	vle16.v	v2,0(a4)
	addiw	a6,a6,1
	add	a4,a4,t5
	vfsub.vv	v2,v2,v1
	vfmadd.vv	v2,v2,v21
	vmv1r.v	v21,v2
	bne	t1,a6,.L111
.L106:
	lw	a4,216(a0)
	vfdiv.vf	v21,v21,fa3
	flw	fa5,212(a0)
	beq	a4,zero,.L112
	fcvt.h.s	fa5,fa5
	ld	a6,224(a0)
	ld	a4,312(a0)
	vfadd.vf	v21,v21,fa5
	add	a6,a6,t0
	vle32.v	v6,0(a6)
	add	a4,a4,t0
	vfsqrt.v	v2,v21
	vle32.v	v4,0(a4)
	vfncvt.f.f.w	v6,v6
	vfncvt.f.f.w	v4,v4
	vfdiv.vv	v2,v6,v2
	vmv1r.v	v3,v2
	vfnmsub.vv	v3,v1,v4
.L113:
	vmv1r.v	v12,v2
	vmv1r.v	v16,v3
	vmv1r.v	v13,v2
	vmv1r.v	v17,v3
	vmv1r.v	v14,v2
	vmv1r.v	v18,v3
	vmv1r.v	v15,v2
	vmv1r.v	v19,v3
	ble	t1,t2,.L114
	mv	a4,t3
	li	a6,0
	vsetvli	a3,zero,e16,m4,ta,ma
.L115:
	vle16.v	v4,0(a4)
	addiw	a6,a6,4
	vfmadd.vv	v4,v12,v16
	vse16.v	v4,0(a4)
	add	a4,a4,a7
	bne	a6,a2,.L115
	vsetvli	zero,a5,e16,m1,ta,ma
.L114:
	add	a4,t3,s1
	mv	a6,s0
	ble	t1,s0,.L119
.L118:
	vle16.v	v1,0(a4)
	addiw	a6,a6,1
	vfmadd.vv	v1,v2,v3
	vse16.v	v1,0(a4)
	add	a4,a4,t5
	bne	t1,a6,.L118
.L119:
	addi	t6,t6,1
	add	t0,t0,s2
	bne	t6,t4,.L117
	ld	s0,144(sp)
	.cfi_remember_state
	.cfi_restore 8
	ld	ra,152(sp)
	.cfi_restore 1
	ld	s1,136(sp)
	.cfi_restore 9
	ld	s2,128(sp)
	.cfi_restore 18
	li	a0,0
	addi	sp,sp,160
	.cfi_def_cfa_offset 0
	jr	ra
.L112:
	.cfi_restore_state
	fcvt.h.s	fa5,fa5
	vfadd.vf	v21,v21,fa5
	vfsqrt.v	v2,v21
	vfrdiv.vf	v2,v2,fa4
	vfmul.vv	v3,v2,v1
	vfsgnjn.vv	v3,v3,v3
	j	.L113
.L170:
	vfdiv.vf	v1,v1,fa3
	j	.L107
.L102:
	li	a6,0
	bgt	t1,zero,.L105
	vfdiv.vf	v1,v20,fa3
	j	.L106
.L127:
	li	a6,0
	j	.L109
.L123:
	.cfi_restore 9
	.cfi_restore 18
	mv	a7,a4
	mv	a6,t1
	j	.L84
.L148:
	sd	a0,104(sp)
	sd	a1,96(sp)
	sd	t5,88(sp)
	fsh	fa3,80(sp)
	sd	t1,72(sp)
	sd	t3,64(sp)
	sd	a3,56(sp)
	sd	a4,48(sp)
	sd	a2,40(sp)
	sd	a5,32(sp)
	sd	t4,24(sp)
	fsh	fa5,22(sp)
	sd	t6,8(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	flw	ft0,%lo(.LC0)(a5)
	ld	a0,104(sp)
	ld	a1,96(sp)
	ld	t5,88(sp)
	flh	fa3,80(sp)
	ld	t1,72(sp)
	ld	t3,64(sp)
	ld	a3,56(sp)
	ld	a4,48(sp)
	ld	a2,40(sp)
	ld	a5,32(sp)
	ld	t4,24(sp)
	flh	fa5,22(sp)
	ld	t6,8(sp)
	j	.L94
.L147:
	sd	a0,120(sp)
	sd	a1,112(sp)
	sd	t5,104(sp)
	fsh	fa3,96(sp)
	sd	t1,88(sp)
	sd	t3,80(sp)
	sd	a3,72(sp)
	sd	a4,64(sp)
	sd	a2,56(sp)
	fsw	fa2,48(sp)
	fsw	fa4,40(sp)
	sd	a5,32(sp)
	sd	t4,24(sp)
	fsh	fa5,22(sp)
	sd	t6,8(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	flw	ft0,%lo(.LC0)(a5)
	ld	a0,120(sp)
	ld	a1,112(sp)
	ld	t5,104(sp)
	flh	fa3,96(sp)
	ld	t1,88(sp)
	ld	t3,80(sp)
	ld	a3,72(sp)
	ld	a4,64(sp)
	ld	a2,56(sp)
	flw	fa2,48(sp)
	flw	fa4,40(sp)
	ld	a5,32(sp)
	ld	t4,24(sp)
	flh	fa5,22(sp)
	ld	t6,8(sp)
	j	.L90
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
