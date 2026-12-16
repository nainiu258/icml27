	.file	"instancenorm_riscv.cpp"
	.option nopic
	.attribute arch, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_v1p0_zicsr2p0_zifencei2p0_zmmul1p0_zaamo1p0_zalrsc1p0_zca1p0_zcd1p0_zve32f1p0_zve32x1p0_zve64d1p0_zve64f1p0_zve64x1p0_zvl128b1p0_zvl32b1p0_zvl64b1p0"
	.attribute unaligned_access, 0
	.attribute stack_align, 16
	.text
	.align	1
	.globl	_ZNK4ncnn18InstanceNorm_riscv15forward_inplaceERNS_3MatERKNS_6OptionE
	.type	_ZNK4ncnn18InstanceNorm_riscv15forward_inplaceERNS_3MatERKNS_6OptionE, @function
_ZNK4ncnn18InstanceNorm_riscv15forward_inplaceERNS_3MatERKNS_6OptionE:
.LFB2473:
	.cfi_startproc
	lw	a3,24(a1)
	addi	sp,sp,-144
	.cfi_def_cfa_offset 144
	sd	ra,136(sp)
	mv	t3,a1
	mv	t0,a0
	.cfi_offset 1, -8
	beq	a3,zero,.L2
	ld	t4,16(a1)
	slliw	a5,t4,3
	divw	a5,a5,a3
	addi	a5,a5,-16
	bne	a5,zero,.L3
	lbu	a5,46(a2)
	beq	a5,zero,.L3
	lbu	a5,47(a2)
	beq	a5,zero,.L4
	ld	ra,136(sp)
	.cfi_remember_state
	.cfi_restore 1
	addi	sp,sp,144
	.cfi_def_cfa_offset 0
	tail	_ZNK4ncnn18InstanceNorm_riscv22forward_inplace_fp16saERNS_3MatERKNS_6OptionE
.L2:
	.cfi_restore_state
	lw	a4,48(a1)
	lw	a5,44(a1)
	lw	a6,52(a1)
	lw	t1,56(a1)
	mulw	a5,a5,a4
	mulw	a6,a6,a5
.L5:
#APP
# 201 "results/raw/T04/build_tree/src/layer/riscv/riscv_usability.h" 1
	csrr a5, vlenb
# 0 "" 2
#NO_APP
	sraiw	a4,a5,31
	srliw	a4,a4,30
	addw	a5,a5,a4
	sraiw	a5,a5,2
	beq	a5,a3,.L100
.L60:
	ld	ra,136(sp)
	.cfi_remember_state
	.cfi_restore 1
	li	a0,0
	addi	sp,sp,144
	.cfi_def_cfa_offset 0
	jr	ra
.L3:
	.cfi_restore_state
	lw	a2,44(t3)
	lw	a5,48(t3)
	lw	a7,52(t3)
	li	a4,1
	mulw	a5,a5,a2
	lw	t1,56(t3)
	mulw	a7,a7,a5
	mv	a6,a7
	bne	a3,a4,.L5
	ble	t1,zero,.L60
	lui	a5,%hi(.LC0)
	fcvt.s.w	fa3,a7
	fmv.s.x	fa2,zero
	flw	ft1,%lo(.LC0)(a5)
	vsetvli	a5,zero,e8,m2,ta,ma
	sd	s0,128(sp)
	sd	s1,120(sp)
	sd	s2,112(sp)
	sext.w	a4,a5
	.cfi_offset 8, -16
	.cfi_offset 9, -24
	.cfi_offset 18, -32
	slli	s2,a5,2
	vsetvli	s1,zero,e32,m1,ta,ma
	li	s0,0
.L26:
	ld	a2,64(t3)
	ld	a3,0(t3)
	vmv.s.x	v1,zero
	mul	a2,t4,a2
	vmv1r.v	v2,v1
	mul	a2,a2,s0
	add	a3,a3,a2
	mv	a1,a3
	mv	a2,a7
	blt	a7,a4,.L8
	vsetvli	zero,a5,e32,m8,ta,ma
.L9:
	vle32.v	v8,0(a1)
	subw	a2,a2,a4
	add	a1,a1,s2
	vfredusum.vs	v2,v8,v2
	bge	a2,a4,.L9
	beq	a2,zero,.L10
.L45:
	vsetvli	zero,a2,e32,m8,ta,ma
	vle32.v	v8,0(a1)
	vfredusum.vs	v8,v8,v2
	vfmv.f.s	fa5,v8
	fdiv.s	fa5,fa5,fa3
	blt	a7,a4,.L52
	vsetvli	zero,a5,e32,m8,ta,ma
.L47:
	mv	a1,a3
	mv	a2,a7
.L12:
	vle32.v	v8,0(a1)
	subw	a2,a2,a4
	add	a1,a1,s2
	vfsub.vf	v8,v8,fa5
	vfmul.vv	v8,v8,v8
	vfredosum.vs	v1,v8,v1
	bge	a2,a4,.L12
.L11:
	ble	a2,zero,.L87
	vsetvli	zero,a2,e32,m8,ta,ma
	vle32.v	v8,0(a1)
	vfsub.vf	v8,v8,fa5
	vfmul.vv	v8,v8,v8
	vfredosum.vs	v1,v8,v1
.L87:
	vfmv.f.s	fa0,v1
.L13:
	fdiv.s	fa0,fa0,fa3
	flw	fa4,212(t0)
	lw	a2,216(t0)
	fadd.s	fa4,fa0,fa4
	beq	a2,zero,.L14
	ld	a1,224(t0)
	ld	a2,312(t0)
	slli	a0,s0,2
	add	a1,a1,a0
	add	a2,a2,a0
	flw	ft0,0(a1)
	flw	fa1,0(a2)
	frflags	a1
	flt.s	a2,fa4,fa2
	fsflags	a1
	bne	a2,zero,.L79
	fsqrt.s	fa4,fa4
.L17:
	fdiv.s	fa4,ft0,fa4
	fnmsub.s	fa5,fa4,fa5,fa1
.L18:
	mv	a2,a7
	blt	a7,a4,.L22
	vsetvli	zero,a5,e32,m8,ta,ma
.L23:
	vle32.v	v8,0(a3)
	subw	a2,a2,a4
	vfmul.vf	v8,v8,fa4
	vfadd.vf	v8,v8,fa5
	vse32.v	v8,0(a3)
	add	a3,a3,s2
	bge	a2,a4,.L23
.L22:
	ble	a2,zero,.L24
	vsetvli	zero,a2,e32,m8,ta,ma
	vle32.v	v8,0(a3)
	vfmul.vf	v8,v8,fa4
	vfadd.vf	v8,v8,fa5
	vse32.v	v8,0(a3)
.L24:
	addi	s0,s0,1
	beq	t1,s0,.L86
	ld	t4,16(t3)
	vsetvli	s1,zero,e32,m1,ta,ma
	j	.L26
.L14:
	frflags	a1
	flt.s	a2,fa4,fa2
	fsflags	a1
	bne	a2,zero,.L80
	fsqrt.s	fa4,fa4
.L21:
	fneg.s	fa5,fa5
	fdiv.s	fa4,ft1,fa4
	fmul.s	fa5,fa5,fa4
	j	.L18
.L10:
	vfmv.f.s	fa5,v2
	fdiv.s	fa5,fa5,fa3
	j	.L47
.L8:
	bgt	a7,zero,.L45
	vfmv.f.s	fa0,v1
	fdiv.s	fa5,fa0,fa3
	j	.L13
.L86:
	ld	s0,128(sp)
	.cfi_restore 8
	ld	ra,136(sp)
	.cfi_restore 1
	ld	s1,120(sp)
	.cfi_restore 9
	ld	s2,112(sp)
	.cfi_restore 18
	li	a0,0
	addi	sp,sp,144
	.cfi_def_cfa_offset 0
	jr	ra
.L100:
	.cfi_def_cfa_offset 144
	.cfi_offset 1, -8
	ble	t1,zero,.L60
	vsetvli	a3,a3,e8,mf4,ta,ma
	addiw	a5,a6,-4
	sd	s0,128(sp)
	sd	s1,120(sp)
	sd	s2,112(sp)
	sd	s3,104(sp)
	.cfi_offset 8, -16
	.cfi_offset 9, -24
	.cfi_offset 18, -32
	.cfi_offset 19, -40
	li	a1,3
	andi	a4,a5,-4
	slli	t4,a3,2
	slli	a0,a3,4
	vsetvli	a5,zero,e32,m4,ta,ma
	li	a2,0
	ble	a6,a1,.L28
	addiw	a2,a4,4
.L28:
	lui	a1,%hi(.LC0)
	flw	fa3,%lo(.LC0)(a1)
	ld	a7,16(t3)
	ld	a1,64(t3)
	mul	a4,a2,a3
	li	t2,0
	vmv.v.i	v20,0
	li	s0,3
	fcvt.s.w	fa5,a6
	vmv4r.v	v4,v20
	li	s1,0
	mul	a1,a1,a7
	slli	s3,a4,2
	ld	a4,0(t3)
	mul	a1,a1,t2
	add	s2,a4,a1
	ble	a6,s0,.L54
.L103:
	mv	a1,s2
	li	a4,0
	vsetvli	a5,zero,e32,m4,ta,ma
.L30:
	vle32.v	v24,0(a1)
	addiw	a4,a4,4
	add	a1,a1,a0
	vfadd.vv	v4,v24,v4
	bne	a4,a2,.L30
	vsetvli	zero,a3,e32,m1,ta,ma
	vfadd.vv	v2,v4,v5
	mv	a7,a2
	vfadd.vv	v2,v2,v6
	vfadd.vv	v2,v2,v7
	ble	a6,a7,.L31
.L104:
	mul	a1,a7,t4
	mv	t6,a7
	add	t5,s2,a1
.L32:
	vle32.v	v1,0(t5)
	addiw	t6,t6,1
	add	t5,t5,t4
	vfadd.vv	v2,v1,v2
	bne	t6,a6,.L32
	vfdiv.vf	v2,v2,fa5
	vsetivli	zero,0,e32,m4,ta,ma
	vmv4r.v	v24,v20
	vsetvli	zero,a3,e32,m1,ta,ma
	vmv1r.v	v8,v2
	vmv1r.v	v9,v2
	vmv1r.v	v10,v2
	vmv1r.v	v11,v2
	ble	a6,s0,.L101
.L49:
	mv	a1,s2
	li	a4,0
	vsetvli	a5,zero,e32,m4,ta,ma
.L34:
	vle32.v	v4,0(a1)
	addiw	a4,a4,4
	add	a1,a1,a0
	vfsub.vv	v4,v4,v8
	vfmacc.vv	v24,v4,v4
	bne	a4,a2,.L34
	vsetvli	zero,a3,e32,m1,ta,ma
	vfadd.vv	v1,v24,v25
	vfadd.vv	v1,v1,v26
	vfadd.vv	v1,v1,v27
	ble	a6,a7,.L35
	mul	a1,a7,t4
.L48:
	add	a1,s2,a1
.L36:
	vle32.v	v3,0(a1)
	addiw	a7,a7,1
	add	a1,a1,t4
	vfsub.vv	v3,v3,v2
	vfmadd.vv	v3,v3,v1
	vmv1r.v	v1,v3
	bne	a7,a6,.L36
.L35:
	vfdiv.vf	v1,v1,fa5
	flw	fa4,212(t0)
	lw	a4,216(t0)
	vfadd.vf	v1,v1,fa4
	beq	a4,zero,.L37
	vfsqrt.v	v1,v1
	ld	a1,224(t0)
	ld	a4,312(t0)
	add	a1,a1,s1
	vle32.v	v3,0(a1)
	add	a4,a4,s1
	vle32.v	v4,0(a4)
	vfdiv.vv	v1,v3,v1
	vmv1r.v	v3,v1
	vfnmsub.vv	v3,v2,v4
.L38:
	vmv1r.v	v12,v1
	vmv1r.v	v16,v3
	vmv1r.v	v13,v1
	vmv1r.v	v17,v3
	vmv1r.v	v14,v1
	vmv1r.v	v18,v3
	vmv1r.v	v15,v1
	vmv1r.v	v19,v3
	ble	a6,s0,.L39
	mv	a4,s2
	li	a1,0
	vsetvli	a5,zero,e32,m4,ta,ma
.L40:
	vle32.v	v4,0(a4)
	addiw	a1,a1,4
	vfmadd.vv	v4,v12,v16
	vse32.v	v4,0(a4)
	add	a4,a4,a0
	bne	a1,a2,.L40
	vsetvli	zero,a3,e32,m1,ta,ma
.L39:
	add	a4,s2,s3
	mv	a1,a2
	ble	a6,a2,.L44
.L43:
	vle32.v	v2,0(a4)
	addiw	a1,a1,1
	vfmadd.vv	v2,v1,v3
	vse32.v	v2,0(a4)
	add	a4,a4,t4
	bne	a1,a6,.L43
.L44:
	addi	t2,t2,1
	add	s1,s1,t4
	beq	t2,t1,.L102
	ld	a1,64(t3)
	ld	a7,16(t3)
	ld	a4,0(t3)
	vsetivli	zero,0,e32,m4,ta,ma
	mul	a1,a1,a7
	vmv4r.v	v4,v20
	mul	a1,a1,t2
	add	s2,a4,a1
	bgt	a6,s0,.L103
.L54:
	vsetvli	zero,a3,e32,m1,ta,ma
	vfadd.vv	v2,v4,v5
	li	a7,0
	vfadd.vv	v2,v2,v6
	vfadd.vv	v2,v2,v7
	bgt	a6,a7,.L104
.L31:
	vfdiv.vf	v2,v2,fa5
	vsetivli	zero,0,e32,m4,ta,ma
	vmv4r.v	v24,v20
	vsetvli	zero,a3,e32,m1,ta,ma
	vmv1r.v	v8,v2
	vmv1r.v	v9,v2
	vmv1r.v	v10,v2
	vmv1r.v	v11,v2
	bgt	a6,s0,.L49
	vfadd.vv	v1,v21,v20
	vfadd.vv	v1,v1,v22
	vfadd.vv	v1,v1,v23
	j	.L35
.L37:
	vfsqrt.v	v1,v1
	vfrdiv.vf	v1,v1,fa3
	vfmul.vv	v3,v1,v2
	vfsgnjn.vv	v3,v3,v3
	j	.L38
.L102:
	ld	s0,128(sp)
	.cfi_remember_state
	.cfi_restore 8
	ld	ra,136(sp)
	.cfi_restore 1
	ld	s1,120(sp)
	.cfi_restore 9
	ld	s2,112(sp)
	.cfi_restore 18
	ld	s3,104(sp)
	.cfi_restore 19
	li	a0,0
	addi	sp,sp,144
	.cfi_def_cfa_offset 0
	jr	ra
.L101:
	.cfi_restore_state
	vfadd.vv	v1,v21,v20
	vfadd.vv	v1,v1,v22
	vfadd.vv	v1,v1,v23
	j	.L48
.L52:
	.cfi_restore 19
	mv	a1,a3
	mv	a2,a7
	j	.L11
.L4:
	.cfi_restore 8
	.cfi_restore 9
	.cfi_restore 18
	ld	ra,136(sp)
	.cfi_restore 1
	addi	sp,sp,144
	.cfi_def_cfa_offset 0
	tail	_ZNK4ncnn18InstanceNorm_riscv21forward_inplace_fp16sERNS_3MatERKNS_6OptionE
.L80:
	.cfi_def_cfa_offset 144
	.cfi_offset 1, -8
	.cfi_offset 8, -16
	.cfi_offset 9, -24
	.cfi_offset 18, -32
	fmv.s	fa0,fa4
	sd	t0,72(sp)
	sd	t3,64(sp)
	fsw	fa3,56(sp)
	sd	a7,48(sp)
	sd	a4,40(sp)
	sd	a3,32(sp)
	sd	a5,24(sp)
	sd	t1,16(sp)
	fsw	fa5,12(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	flw	ft1,%lo(.LC0)(a5)
	fmv.s	fa4,fa0
	ld	t0,72(sp)
	ld	t3,64(sp)
	fmv.s.x	fa2,zero
	flw	fa3,56(sp)
	ld	a7,48(sp)
	ld	a4,40(sp)
	ld	a3,32(sp)
	ld	a5,24(sp)
	ld	t1,16(sp)
	flw	fa5,12(sp)
	j	.L21
.L79:
	fmv.s	fa0,fa4
	sd	t0,88(sp)
	sd	t3,80(sp)
	fsw	fa3,72(sp)
	sd	a7,64(sp)
	sd	a4,56(sp)
	sd	a3,48(sp)
	fsw	fa1,40(sp)
	fsw	ft0,32(sp)
	sd	a5,24(sp)
	sd	t1,16(sp)
	fsw	fa5,12(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	flw	ft1,%lo(.LC0)(a5)
	fmv.s	fa4,fa0
	ld	t0,88(sp)
	ld	t3,80(sp)
	fmv.s.x	fa2,zero
	flw	fa3,72(sp)
	ld	a7,64(sp)
	ld	a4,56(sp)
	ld	a3,48(sp)
	flw	fa1,40(sp)
	flw	ft0,32(sp)
	ld	a5,24(sp)
	ld	t1,16(sp)
	flw	fa5,12(sp)
	j	.L17
	.cfi_endproc
.LFE2473:
	.size	_ZNK4ncnn18InstanceNorm_riscv15forward_inplaceERNS_3MatERKNS_6OptionE, .-_ZNK4ncnn18InstanceNorm_riscv15forward_inplaceERNS_3MatERKNS_6OptionE
	.section	.text._ZN4ncnn18InstanceNorm_riscvD2Ev,"axG",@progbits,_ZN4ncnn18InstanceNorm_riscvD5Ev,comdat
	.align	1
	.weak	_ZN4ncnn18InstanceNorm_riscvD2Ev
	.type	_ZN4ncnn18InstanceNorm_riscvD2Ev, @function
_ZN4ncnn18InstanceNorm_riscvD2Ev:
.LFB2823:
	.cfi_startproc
	.cfi_personality 0x9b,DW.ref.__gxx_personality_v0
	.cfi_lsda 0x1b,.LLSDA2823
	addi	sp,sp,-32
	.cfi_def_cfa_offset 32
	lui	a4,%hi(_ZTVN4ncnn12InstanceNormE+16)
	ld	a3,320(a0)
	sd	ra,24(sp)
	.cfi_offset 1, -8
	addi	a4,a4,%lo(_ZTVN4ncnn12InstanceNormE+16)
	sd	a4,0(a0)
	mv	a5,a0
	beq	a3,zero,.L107
	li	a2,-1
	amoadd.w.aqrl	a4,a2,0(a3)
	addw	a4,a4,a2
	beq	a4,zero,.L121
.L107:
	ld	a4,232(a5)
	beq	a4,zero,.L111
	li	a2,-1
	amoadd.w.aqrl	a3,a2,0(a4)
	addw	a4,a3,a2
	bne	a4,zero,.L111
	ld	a0,256(a5)
	ld	a1,224(a5)
	beq	a0,zero,.L113
	ld	a4,0(a0)
	sd	a5,8(sp)
	ld	a4,24(a4)
	jalr	a4
	ld	a5,8(sp)
.L111:
	ld	ra,24(sp)
	.cfi_remember_state
	.cfi_restore 1
	mv	a0,a5
	addi	sp,sp,32
	.cfi_def_cfa_offset 0
.LEHB0:
	tail	_ZN4ncnn5LayerD2Ev
.LEHE0:
.L121:
	.cfi_restore_state
	ld	a0,344(a0)
	ld	a1,312(a5)
	beq	a0,zero,.L109
	ld	a4,0(a0)
	sd	a5,8(sp)
	ld	a4,24(a4)
	jalr	a4
	ld	a5,8(sp)
	j	.L107
.L113:
	beq	a1,zero,.L111
	mv	a0,a1
	sd	a5,8(sp)
	call	free
	ld	a5,8(sp)
	j	.L111
.L109:
	beq	a1,zero,.L107
	mv	a0,a1
	sd	a5,8(sp)
	call	free
	ld	a5,8(sp)
	j	.L107
	.cfi_endproc
.LFE2823:
	.section	.gcc_except_table._ZN4ncnn18InstanceNorm_riscvD2Ev,"aG",@progbits,_ZN4ncnn18InstanceNorm_riscvD5Ev,comdat
.LLSDA2823:
	.byte	0xff
	.byte	0xff
	.byte	0x1
	.uleb128 .LLSDACSE2823-.LLSDACSB2823
.LLSDACSB2823:
	.uleb128 .LEHB0-.LFB2823
	.uleb128 .LEHE0-.LEHB0
	.uleb128 0
	.uleb128 0
.LLSDACSE2823:
	.section	.text._ZN4ncnn18InstanceNorm_riscvD2Ev,"axG",@progbits,_ZN4ncnn18InstanceNorm_riscvD5Ev,comdat
	.size	_ZN4ncnn18InstanceNorm_riscvD2Ev, .-_ZN4ncnn18InstanceNorm_riscvD2Ev
	.weak	_ZN4ncnn18InstanceNorm_riscvD1Ev
	.set	_ZN4ncnn18InstanceNorm_riscvD1Ev,_ZN4ncnn18InstanceNorm_riscvD2Ev
	.section	.text._ZN4ncnn18InstanceNorm_riscvD0Ev,"axG",@progbits,_ZN4ncnn18InstanceNorm_riscvD5Ev,comdat
	.align	1
	.weak	_ZN4ncnn18InstanceNorm_riscvD0Ev
	.type	_ZN4ncnn18InstanceNorm_riscvD0Ev, @function
_ZN4ncnn18InstanceNorm_riscvD0Ev:
.LFB2825:
	.cfi_startproc
	.cfi_personality 0x9b,DW.ref.__gxx_personality_v0
	.cfi_lsda 0x1b,.LLSDA2825
	addi	sp,sp,-16
	.cfi_def_cfa_offset 16
	lui	a5,%hi(_ZTVN4ncnn12InstanceNormE+16)
	ld	a4,320(a0)
	sd	s0,0(sp)
	sd	ra,8(sp)
	.cfi_offset 8, -16
	.cfi_offset 1, -8
	addi	a5,a5,%lo(_ZTVN4ncnn12InstanceNormE+16)
	sd	a5,0(a0)
	mv	s0,a0
	beq	a4,zero,.L124
	li	a3,-1
	amoadd.w.aqrl	a5,a3,0(a4)
	addw	a5,a5,a3
	beq	a5,zero,.L138
.L124:
	ld	a5,232(s0)
	beq	a5,zero,.L128
	li	a3,-1
	amoadd.w.aqrl	a4,a3,0(a5)
	addw	a5,a4,a3
	bne	a5,zero,.L128
	ld	a0,256(s0)
	ld	a1,224(s0)
	beq	a0,zero,.L130
	ld	a5,0(a0)
	ld	a5,24(a5)
	jalr	a5
.L128:
	mv	a0,s0
	call	_ZN4ncnn5LayerD2Ev
	mv	a0,s0
	ld	s0,0(sp)
	.cfi_remember_state
	.cfi_restore 8
	ld	ra,8(sp)
	.cfi_restore 1
	addi	sp,sp,16
	.cfi_def_cfa_offset 0
.LEHB1:
	tail	_ZdlPv
.LEHE1:
.L138:
	.cfi_restore_state
	ld	a0,344(a0)
	ld	a1,312(s0)
	beq	a0,zero,.L126
	ld	a5,0(a0)
	ld	a5,24(a5)
	jalr	a5
	j	.L124
.L130:
	beq	a1,zero,.L128
	mv	a0,a1
	call	free
	j	.L128
.L126:
	beq	a1,zero,.L124
	mv	a0,a1
	call	free
	j	.L124
	.cfi_endproc
.LFE2825:
	.section	.gcc_except_table._ZN4ncnn18InstanceNorm_riscvD0Ev,"aG",@progbits,_ZN4ncnn18InstanceNorm_riscvD5Ev,comdat
.LLSDA2825:
	.byte	0xff
	.byte	0xff
	.byte	0x1
	.uleb128 .LLSDACSE2825-.LLSDACSB2825
.LLSDACSB2825:
	.uleb128 .LEHB1-.LFB2825
	.uleb128 .LEHE1-.LEHB1
	.uleb128 0
	.uleb128 0
.LLSDACSE2825:
	.section	.text._ZN4ncnn18InstanceNorm_riscvD0Ev,"axG",@progbits,_ZN4ncnn18InstanceNorm_riscvD5Ev,comdat
	.size	_ZN4ncnn18InstanceNorm_riscvD0Ev, .-_ZN4ncnn18InstanceNorm_riscvD0Ev
	.section	.text._ZN4ncnn12InstanceNormD2Ev,"axG",@progbits,_ZN4ncnn12InstanceNormD5Ev,comdat
	.align	1
	.weak	_ZN4ncnn12InstanceNormD2Ev
	.type	_ZN4ncnn12InstanceNormD2Ev, @function
_ZN4ncnn12InstanceNormD2Ev:
.LFB2468:
	.cfi_startproc
	.cfi_personality 0x9b,DW.ref.__gxx_personality_v0
	.cfi_lsda 0x1b,.LLSDA2468
	addi	sp,sp,-32
	.cfi_def_cfa_offset 32
	lui	a4,%hi(_ZTVN4ncnn12InstanceNormE+16)
	ld	a3,320(a0)
	sd	ra,24(sp)
	.cfi_offset 1, -8
	addi	a4,a4,%lo(_ZTVN4ncnn12InstanceNormE+16)
	sd	a4,0(a0)
	mv	a5,a0
	beq	a3,zero,.L141
	li	a2,-1
	amoadd.w.aqrl	a4,a2,0(a3)
	addw	a4,a4,a2
	beq	a4,zero,.L155
.L141:
	ld	a4,232(a5)
	beq	a4,zero,.L145
	li	a2,-1
	amoadd.w.aqrl	a3,a2,0(a4)
	addw	a4,a3,a2
	bne	a4,zero,.L145
	ld	a0,256(a5)
	ld	a1,224(a5)
	beq	a0,zero,.L147
	ld	a4,0(a0)
	sd	a5,8(sp)
	ld	a4,24(a4)
	jalr	a4
	ld	a5,8(sp)
.L145:
	ld	ra,24(sp)
	.cfi_remember_state
	.cfi_restore 1
	mv	a0,a5
	addi	sp,sp,32
	.cfi_def_cfa_offset 0
.LEHB2:
	tail	_ZN4ncnn5LayerD2Ev
.LEHE2:
.L155:
	.cfi_restore_state
	ld	a0,344(a0)
	ld	a1,312(a5)
	beq	a0,zero,.L143
	ld	a4,0(a0)
	sd	a5,8(sp)
	ld	a4,24(a4)
	jalr	a4
	ld	a5,8(sp)
	j	.L141
.L147:
	beq	a1,zero,.L145
	mv	a0,a1
	sd	a5,8(sp)
	call	free
	ld	a5,8(sp)
	j	.L145
.L143:
	beq	a1,zero,.L141
	mv	a0,a1
	sd	a5,8(sp)
	call	free
	ld	a5,8(sp)
	j	.L141
	.cfi_endproc
.LFE2468:
	.section	.gcc_except_table._ZN4ncnn12InstanceNormD2Ev,"aG",@progbits,_ZN4ncnn12InstanceNormD5Ev,comdat
.LLSDA2468:
	.byte	0xff
	.byte	0xff
	.byte	0x1
	.uleb128 .LLSDACSE2468-.LLSDACSB2468
.LLSDACSB2468:
	.uleb128 .LEHB2-.LFB2468
	.uleb128 .LEHE2-.LEHB2
	.uleb128 0
	.uleb128 0
.LLSDACSE2468:
	.section	.text._ZN4ncnn12InstanceNormD2Ev,"axG",@progbits,_ZN4ncnn12InstanceNormD5Ev,comdat
	.size	_ZN4ncnn12InstanceNormD2Ev, .-_ZN4ncnn12InstanceNormD2Ev
	.weak	_ZN4ncnn12InstanceNormD1Ev
	.set	_ZN4ncnn12InstanceNormD1Ev,_ZN4ncnn12InstanceNormD2Ev
	.section	.text._ZN4ncnn12InstanceNormD0Ev,"axG",@progbits,_ZN4ncnn12InstanceNormD5Ev,comdat
	.align	1
	.weak	_ZN4ncnn12InstanceNormD0Ev
	.type	_ZN4ncnn12InstanceNormD0Ev, @function
_ZN4ncnn12InstanceNormD0Ev:
.LFB2470:
	.cfi_startproc
	.cfi_personality 0x9b,DW.ref.__gxx_personality_v0
	.cfi_lsda 0x1b,.LLSDA2470
	addi	sp,sp,-16
	.cfi_def_cfa_offset 16
	lui	a5,%hi(_ZTVN4ncnn12InstanceNormE+16)
	ld	a4,320(a0)
	sd	s0,0(sp)
	sd	ra,8(sp)
	.cfi_offset 8, -16
	.cfi_offset 1, -8
	addi	a5,a5,%lo(_ZTVN4ncnn12InstanceNormE+16)
	sd	a5,0(a0)
	mv	s0,a0
	beq	a4,zero,.L158
	li	a3,-1
	amoadd.w.aqrl	a5,a3,0(a4)
	addw	a5,a5,a3
	beq	a5,zero,.L172
.L158:
	ld	a5,232(s0)
	beq	a5,zero,.L162
	li	a3,-1
	amoadd.w.aqrl	a4,a3,0(a5)
	addw	a5,a4,a3
	bne	a5,zero,.L162
	ld	a0,256(s0)
	ld	a1,224(s0)
	beq	a0,zero,.L164
	ld	a5,0(a0)
	ld	a5,24(a5)
	jalr	a5
.L162:
	mv	a0,s0
	call	_ZN4ncnn5LayerD2Ev
	mv	a0,s0
	ld	s0,0(sp)
	.cfi_remember_state
	.cfi_restore 8
	ld	ra,8(sp)
	.cfi_restore 1
	addi	sp,sp,16
	.cfi_def_cfa_offset 0
.LEHB3:
	tail	_ZdlPv
.LEHE3:
.L172:
	.cfi_restore_state
	ld	a0,344(a0)
	ld	a1,312(s0)
	beq	a0,zero,.L160
	ld	a5,0(a0)
	ld	a5,24(a5)
	jalr	a5
	j	.L158
.L164:
	beq	a1,zero,.L162
	mv	a0,a1
	call	free
	j	.L162
.L160:
	beq	a1,zero,.L158
	mv	a0,a1
	call	free
	j	.L158
	.cfi_endproc
.LFE2470:
	.section	.gcc_except_table._ZN4ncnn12InstanceNormD0Ev,"aG",@progbits,_ZN4ncnn12InstanceNormD5Ev,comdat
.LLSDA2470:
	.byte	0xff
	.byte	0xff
	.byte	0x1
	.uleb128 .LLSDACSE2470-.LLSDACSB2470
.LLSDACSB2470:
	.uleb128 .LEHB3-.LFB2470
	.uleb128 .LEHE3-.LEHB3
	.uleb128 0
	.uleb128 0
.LLSDACSE2470:
	.section	.text._ZN4ncnn12InstanceNormD0Ev,"axG",@progbits,_ZN4ncnn12InstanceNormD5Ev,comdat
	.size	_ZN4ncnn12InstanceNormD0Ev, .-_ZN4ncnn12InstanceNormD0Ev
	.text
	.align	1
	.globl	_ZN4ncnn18InstanceNorm_riscvC2Ev
	.type	_ZN4ncnn18InstanceNorm_riscvC2Ev, @function
_ZN4ncnn18InstanceNorm_riscvC2Ev:
.LFB2471:
	.cfi_startproc
	.cfi_personality 0x9b,DW.ref.__gxx_personality_v0
	.cfi_lsda 0x1b,.LLSDA2471
	addi	sp,sp,-32
	.cfi_def_cfa_offset 32
	sd	s0,16(sp)
	sd	ra,24(sp)
	.cfi_offset 8, -16
	.cfi_offset 1, -8
	mv	s0,a0
.LEHB4:
	call	_ZN4ncnn12InstanceNormC2Ev
.LEHE4:
	lui	a5,%hi(_ZTVN4ncnn18InstanceNorm_riscvE+16)
	addi	a5,a5,%lo(_ZTVN4ncnn18InstanceNorm_riscvE+16)
	li	a4,1
	sd	a5,0(s0)
	sb	a4,11(s0)
.LEHB5:
	call	_ZN4ncnn22cpu_support_riscv_zvfhEv
.LEHE5:
	snez	a0,a0
	ld	ra,24(sp)
	.cfi_remember_state
	.cfi_restore 1
	sb	a0,13(s0)
	ld	s0,16(sp)
	.cfi_restore 8
	addi	sp,sp,32
	.cfi_def_cfa_offset 0
	jr	ra
.L175:
	.cfi_restore_state
	sd	s1,8(sp)
	.cfi_offset 9, -24
	mv	s1,a0
	mv	a0,s0
	call	_ZN4ncnn12InstanceNormD2Ev
	mv	a0,s1
.LEHB6:
	call	_Unwind_Resume
.LEHE6:
	.cfi_endproc
.LFE2471:
	.section	.gcc_except_table,"a",@progbits
.LLSDA2471:
	.byte	0xff
	.byte	0xff
	.byte	0x1
	.uleb128 .LLSDACSE2471-.LLSDACSB2471
.LLSDACSB2471:
	.uleb128 .LEHB4-.LFB2471
	.uleb128 .LEHE4-.LEHB4
	.uleb128 0
	.uleb128 0
	.uleb128 .LEHB5-.LFB2471
	.uleb128 .LEHE5-.LEHB5
	.uleb128 .L175-.LFB2471
	.uleb128 0
	.uleb128 .LEHB6-.LFB2471
	.uleb128 .LEHE6-.LEHB6
	.uleb128 0
	.uleb128 0
.LLSDACSE2471:
	.text
	.size	_ZN4ncnn18InstanceNorm_riscvC2Ev, .-_ZN4ncnn18InstanceNorm_riscvC2Ev
	.globl	_ZN4ncnn18InstanceNorm_riscvC1Ev
	.set	_ZN4ncnn18InstanceNorm_riscvC1Ev,_ZN4ncnn18InstanceNorm_riscvC2Ev
	.weak	_ZTSN4ncnn18InstanceNorm_riscvE
	.section	.rodata._ZTSN4ncnn18InstanceNorm_riscvE,"aG",@progbits,_ZTSN4ncnn18InstanceNorm_riscvE,comdat
	.align	3
	.type	_ZTSN4ncnn18InstanceNorm_riscvE, @object
	.size	_ZTSN4ncnn18InstanceNorm_riscvE, 28
_ZTSN4ncnn18InstanceNorm_riscvE:
	.string	"N4ncnn18InstanceNorm_riscvE"
	.weak	_ZTIN4ncnn18InstanceNorm_riscvE
	.section	.rodata._ZTIN4ncnn18InstanceNorm_riscvE,"aG",@progbits,_ZTIN4ncnn18InstanceNorm_riscvE,comdat
	.align	3
	.type	_ZTIN4ncnn18InstanceNorm_riscvE, @object
	.size	_ZTIN4ncnn18InstanceNorm_riscvE, 24
_ZTIN4ncnn18InstanceNorm_riscvE:
	.dword	_ZTVN10__cxxabiv120__si_class_type_infoE+16
	.dword	_ZTSN4ncnn18InstanceNorm_riscvE
	.dword	_ZTIN4ncnn12InstanceNormE
	.weak	_ZTVN4ncnn18InstanceNorm_riscvE
	.section	.rodata._ZTVN4ncnn18InstanceNorm_riscvE,"aG",@progbits,_ZTVN4ncnn18InstanceNorm_riscvE,comdat
	.align	3
	.type	_ZTVN4ncnn18InstanceNorm_riscvE, @object
	.size	_ZTVN4ncnn18InstanceNorm_riscvE, 96
_ZTVN4ncnn18InstanceNorm_riscvE:
	.dword	0
	.dword	_ZTIN4ncnn18InstanceNorm_riscvE
	.dword	_ZN4ncnn18InstanceNorm_riscvD1Ev
	.dword	_ZN4ncnn18InstanceNorm_riscvD0Ev
	.dword	_ZN4ncnn12InstanceNorm10load_paramERKNS_9ParamDictE
	.dword	_ZN4ncnn12InstanceNorm10load_modelERKNS_8ModelBinE
	.dword	_ZN4ncnn5Layer15create_pipelineERKNS_6OptionE
	.dword	_ZN4ncnn5Layer16destroy_pipelineERKNS_6OptionE
	.dword	_ZNK4ncnn5Layer7forwardERKSt6vectorINS_3MatESaIS2_EERS4_RKNS_6OptionE
	.dword	_ZNK4ncnn5Layer7forwardERKNS_3MatERS1_RKNS_6OptionE
	.dword	_ZNK4ncnn5Layer15forward_inplaceERSt6vectorINS_3MatESaIS2_EERKNS_6OptionE
	.dword	_ZNK4ncnn18InstanceNorm_riscv15forward_inplaceERNS_3MatERKNS_6OptionE
	.section	.srodata.cst4,"aM",@progbits,4
	.align	2
.LC0:
	.word	1065353216
	.hidden	DW.ref.__gxx_personality_v0
	.weak	DW.ref.__gxx_personality_v0
	.section	.sdata.DW.ref.__gxx_personality_v0,"awG",@progbits,DW.ref.__gxx_personality_v0,comdat
	.align	3
	.type	DW.ref.__gxx_personality_v0, @object
	.size	DW.ref.__gxx_personality_v0, 8
DW.ref.__gxx_personality_v0:
	.dword	__gxx_personality_v0
	.globl	__gxx_personality_v0
	.ident	"GCC: () 15.1.0"
	.section	.note.GNU-stack,"",@progbits
