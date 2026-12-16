	.file	"baseline_fp32.cpp"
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
	lw	a5,24(a1)
	mv	a6,a1
	mv	t1,a0
	beq	a5,zero,.L2
	ld	a3,16(a1)
	slliw	a4,a3,3
	divw	a4,a4,a5
	addi	a4,a4,-16
	bne	a4,zero,.L3
	lbu	a4,46(a2)
	beq	a4,zero,.L3
	lbu	a5,47(a2)
	beq	a5,zero,.L4
	tail	_ZNK4ncnn18InstanceNorm_riscv22forward_inplace_fp16saERNS_3MatERKNS_6OptionE
.L2:
	lw	a3,48(a1)
	lw	a4,44(a1)
	lw	t5,52(a1)
	lw	a7,56(a1)
	mulw	a4,a4,a3
	mulw	t5,t5,a4
.L5:
#APP
# 201 "results/raw/T04/build_tree/src/layer/riscv/riscv_usability.h" 1
	csrr a4, vlenb
# 0 "" 2
#NO_APP
	sraiw	a3,a4,31
	srliw	a3,a3,30
	addw	a4,a4,a3
	sraiw	a4,a4,2
	beq	a4,a5,.L73
.L60:
	li	a0,0
	ret
.L3:
	lw	a1,44(a6)
	lw	a4,48(a6)
	lw	a0,52(a6)
	li	a2,1
	mulw	a4,a4,a1
	lw	a7,56(a6)
	mulw	a0,a0,a4
	mv	t5,a0
	bne	a5,a2,.L5
	ble	a7,zero,.L60
	lui	a5,%hi(.LC0)
	flw	ft1,%lo(.LC0)(a5)
	ld	a5,64(a6)
	li	t3,0
	vsetvli	t4,zero,e32,m1,ta,ma
	mul	a3,a3,a5
	ld	a4,0(a6)
	vmv.s.x	v1,zero
	addi	sp,sp,-112
	.cfi_def_cfa_offset 112
	sd	ra,104(sp)
	.cfi_offset 1, -8
	fcvt.s.w	fa3,a0
	fmv.s.x	fa2,zero
	vmv1r.v	v2,v1
	mul	a3,a3,t3
	add	a4,a4,a3
	ble	a0,zero,.L8
.L75:
	mv	a2,a4
	mv	a3,a0
.L9:
	vsetvli	a5,a3,e32,m8,ta,ma
	vle32.v	v8,0(a2)
	slli	a1,a5,2
	subw	a3,a3,a5
	add	a2,a2,a1
	vfredusum.vs	v2,v8,v2
	bgt	a3,zero,.L9
	vfmv.f.s	fa5,v2
	mv	a2,a4
	fdiv.s	fa5,fa5,fa3
	mv	a3,a0
.L12:
	vsetvli	a5,a3,e32,m8,ta,ma
	vle32.v	v8,0(a2)
	slli	a1,a5,2
	subw	a3,a3,a5
	add	a2,a2,a1
	vfsub.vf	v8,v8,fa5
	vfmul.vv	v8,v8,v8
	vfredosum.vs	v1,v8,v1
	bgt	a3,zero,.L12
	vfmv.f.s	fa0,v1
	flw	fa4,212(t1)
	fdiv.s	fa0,fa0,fa3
	lw	a5,216(t1)
	fadd.s	fa4,fa0,fa4
	beq	a5,zero,.L13
.L76:
	ld	a3,224(t1)
	ld	a5,312(t1)
	slli	a2,t3,2
	add	a3,a3,a2
	add	a5,a5,a2
	flw	ft0,0(a3)
	flw	fa1,0(a5)
	frflags	a3
	flt.s	a5,fa4,fa2
	fsflags	a3
	bne	a5,zero,.L56
	fsqrt.s	fa4,fa4
.L16:
	fdiv.s	fa4,ft0,fa4
	fnmsub.s	fa5,fa5,fa4,fa1
.L17:
	mv	a3,a0
	ble	a0,zero,.L24
.L21:
	vsetvli	a5,a3,e32,m8,ta,ma
	vle32.v	v8,0(a4)
	slli	a2,a5,2
	subw	a3,a3,a5
	vfmul.vf	v8,v8,fa4
	vfadd.vf	v8,v8,fa5
	vse32.v	v8,0(a4)
	add	a4,a4,a2
	bgt	a3,zero,.L21
.L24:
	addi	t3,t3,1
	beq	t3,a7,.L74
	ld	a3,16(a6)
	ld	a5,64(a6)
	vsetvli	zero,t4,e32,m1,ta,ma
	ld	a4,0(a6)
	mul	a3,a3,a5
	vmv.s.x	v1,zero
	vmv1r.v	v2,v1
	mul	a3,a3,t3
	add	a4,a4,a3
	bgt	a0,zero,.L75
.L8:
	vfmv.f.s	fa0,v1
	flw	fa4,212(t1)
	fdiv.s	fa0,fa0,fa3
	lw	a5,216(t1)
	vfmv.f.s	fa5,v1
	fadd.s	fa4,fa0,fa4
	fdiv.s	fa5,fa5,fa3
	bne	a5,zero,.L76
.L13:
	frflags	a3
	flt.s	a5,fa4,fa2
	fsflags	a3
	bne	a5,zero,.L57
	fsqrt.s	fa4,fa4
.L20:
	fneg.s	fa5,fa5
	fdiv.s	fa4,ft1,fa4
	fmul.s	fa5,fa5,fa4
	j	.L17
.L74:
	ld	ra,104(sp)
	.cfi_restore 1
	li	a0,0
	addi	sp,sp,112
	.cfi_def_cfa_offset 0
	jr	ra
.L73:
	ble	a7,zero,.L60
	vsetvli	a5,a5,e32,m1,ta,ma
	lui	a4,%hi(.LC0)
	flw	fa3,%lo(.LC0)(a4)
	vmv.v.i	v5,0
	fcvt.s.w	fa5,t5
	slli	a2,a5,2
	li	t4,0
	li	t3,0
.L34:
	ld	a3,64(a6)
	ld	a1,16(a6)
	ld	a4,0(a6)
	vmv1r.v	v1,v5
	mul	a3,a3,a1
	vmv1r.v	v2,v5
	mul	a3,a3,t3
	add	a4,a4,a3
	ble	t5,zero,.L26
	mv	a0,a4
	mv	a1,a4
	li	a3,0
.L27:
	vle32.v	v3,0(a1)
	addiw	a3,a3,1
	add	a1,a1,a2
	vfadd.vv	v1,v3,v1
	bne	t5,a3,.L27
	vfdiv.vf	v3,v1,fa5
	li	a1,0
.L30:
	vle32.v	v1,0(a0)
	addiw	a1,a1,1
	add	a0,a0,a2
	vfsub.vv	v1,v1,v3
	vfmadd.vv	v1,v1,v2
	vmv1r.v	v2,v1
	bne	a1,a3,.L30
.L29:
	vfdiv.vf	v2,v2,fa5
	flw	fa4,212(t1)
	lw	a3,216(t1)
	vfadd.vf	v2,v2,fa4
	beq	a3,zero,.L31
	vfsqrt.v	v2,v2
	ld	a1,224(t1)
	ld	a3,312(t1)
	add	a1,a1,t4
	vle32.v	v4,0(a1)
	add	a3,a3,t4
	vle32.v	v1,0(a3)
	vfdiv.vv	v2,v4,v2
	vmv1r.v	v4,v2
	vfnmsub.vv	v4,v3,v1
.L32:
	li	a3,0
	ble	t5,zero,.L36
.L35:
	vle32.v	v1,0(a4)
	addiw	a3,a3,1
	vfmadd.vv	v1,v2,v4
	vse32.v	v1,0(a4)
	add	a4,a4,a2
	bne	t5,a3,.L35
.L36:
	addi	t3,t3,1
	add	t4,t4,a2
	bne	t3,a7,.L34
	j	.L60
.L31:
	vfsqrt.v	v2,v2
	vfrdiv.vf	v2,v2,fa3
	vfmul.vv	v4,v2,v3
	vfsgnjn.vv	v4,v4,v4
	j	.L32
.L26:
	vfdiv.vf	v3,v5,fa5
	j	.L29
.L4:
	tail	_ZNK4ncnn18InstanceNorm_riscv21forward_inplace_fp16sERNS_3MatERKNS_6OptionE
.L56:
	.cfi_def_cfa_offset 112
	.cfi_offset 1, -8
	fmv.s	fa0,fa4
	sd	t1,88(sp)
	sd	a6,80(sp)
	fsw	fa3,72(sp)
	sd	a0,64(sp)
	sd	t3,56(sp)
	sd	a4,48(sp)
	fsw	fa1,40(sp)
	fsw	ft0,32(sp)
	sd	a7,24(sp)
	fsw	fa5,20(sp)
	sd	t4,8(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	fmv.s	fa4,fa0
	ld	t1,88(sp)
	ld	a6,80(sp)
	flw	ft1,%lo(.LC0)(a5)
	fmv.s.x	fa2,zero
	flw	fa3,72(sp)
	ld	a0,64(sp)
	ld	t3,56(sp)
	ld	a4,48(sp)
	flw	fa1,40(sp)
	flw	ft0,32(sp)
	ld	a7,24(sp)
	flw	fa5,20(sp)
	ld	t4,8(sp)
	j	.L16
.L57:
	fmv.s	fa0,fa4
	sd	t1,72(sp)
	sd	a6,64(sp)
	fsw	fa3,56(sp)
	sd	a0,48(sp)
	sd	t3,40(sp)
	sd	a4,32(sp)
	sd	a7,24(sp)
	fsw	fa5,20(sp)
	sd	t4,8(sp)
	call	sqrtf
	lui	a5,%hi(.LC0)
	fmv.s	fa4,fa0
	ld	t1,72(sp)
	ld	a6,64(sp)
	flw	ft1,%lo(.LC0)(a5)
	fmv.s.x	fa2,zero
	flw	fa3,56(sp)
	ld	a0,48(sp)
	ld	t3,40(sp)
	ld	a4,32(sp)
	ld	a7,24(sp)
	flw	fa5,20(sp)
	ld	t4,8(sp)
	j	.L20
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
	beq	a3,zero,.L79
	li	a2,-1
	amoadd.w.aqrl	a4,a2,0(a3)
	addw	a4,a4,a2
	beq	a4,zero,.L93
.L79:
	ld	a4,232(a5)
	beq	a4,zero,.L83
	li	a2,-1
	amoadd.w.aqrl	a3,a2,0(a4)
	addw	a4,a3,a2
	bne	a4,zero,.L83
	ld	a0,256(a5)
	ld	a1,224(a5)
	beq	a0,zero,.L85
	ld	a4,0(a0)
	sd	a5,8(sp)
	ld	a4,24(a4)
	jalr	a4
	ld	a5,8(sp)
.L83:
	ld	ra,24(sp)
	.cfi_remember_state
	.cfi_restore 1
	mv	a0,a5
	addi	sp,sp,32
	.cfi_def_cfa_offset 0
.LEHB0:
	tail	_ZN4ncnn5LayerD2Ev
.LEHE0:
.L93:
	.cfi_restore_state
	ld	a0,344(a0)
	ld	a1,312(a5)
	beq	a0,zero,.L81
	ld	a4,0(a0)
	sd	a5,8(sp)
	ld	a4,24(a4)
	jalr	a4
	ld	a5,8(sp)
	j	.L79
.L85:
	beq	a1,zero,.L83
	mv	a0,a1
	sd	a5,8(sp)
	call	free
	ld	a5,8(sp)
	j	.L83
.L81:
	beq	a1,zero,.L79
	mv	a0,a1
	sd	a5,8(sp)
	call	free
	ld	a5,8(sp)
	j	.L79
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
	beq	a4,zero,.L96
	li	a3,-1
	amoadd.w.aqrl	a5,a3,0(a4)
	addw	a5,a5,a3
	beq	a5,zero,.L110
.L96:
	ld	a5,232(s0)
	beq	a5,zero,.L100
	li	a3,-1
	amoadd.w.aqrl	a4,a3,0(a5)
	addw	a5,a4,a3
	bne	a5,zero,.L100
	ld	a0,256(s0)
	ld	a1,224(s0)
	beq	a0,zero,.L102
	ld	a5,0(a0)
	ld	a5,24(a5)
	jalr	a5
.L100:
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
.L110:
	.cfi_restore_state
	ld	a0,344(a0)
	ld	a1,312(s0)
	beq	a0,zero,.L98
	ld	a5,0(a0)
	ld	a5,24(a5)
	jalr	a5
	j	.L96
.L102:
	beq	a1,zero,.L100
	mv	a0,a1
	call	free
	j	.L100
.L98:
	beq	a1,zero,.L96
	mv	a0,a1
	call	free
	j	.L96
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
	beq	a3,zero,.L113
	li	a2,-1
	amoadd.w.aqrl	a4,a2,0(a3)
	addw	a4,a4,a2
	beq	a4,zero,.L127
.L113:
	ld	a4,232(a5)
	beq	a4,zero,.L117
	li	a2,-1
	amoadd.w.aqrl	a3,a2,0(a4)
	addw	a4,a3,a2
	bne	a4,zero,.L117
	ld	a0,256(a5)
	ld	a1,224(a5)
	beq	a0,zero,.L119
	ld	a4,0(a0)
	sd	a5,8(sp)
	ld	a4,24(a4)
	jalr	a4
	ld	a5,8(sp)
.L117:
	ld	ra,24(sp)
	.cfi_remember_state
	.cfi_restore 1
	mv	a0,a5
	addi	sp,sp,32
	.cfi_def_cfa_offset 0
.LEHB2:
	tail	_ZN4ncnn5LayerD2Ev
.LEHE2:
.L127:
	.cfi_restore_state
	ld	a0,344(a0)
	ld	a1,312(a5)
	beq	a0,zero,.L115
	ld	a4,0(a0)
	sd	a5,8(sp)
	ld	a4,24(a4)
	jalr	a4
	ld	a5,8(sp)
	j	.L113
.L119:
	beq	a1,zero,.L117
	mv	a0,a1
	sd	a5,8(sp)
	call	free
	ld	a5,8(sp)
	j	.L117
.L115:
	beq	a1,zero,.L113
	mv	a0,a1
	sd	a5,8(sp)
	call	free
	ld	a5,8(sp)
	j	.L113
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
	beq	a4,zero,.L130
	li	a3,-1
	amoadd.w.aqrl	a5,a3,0(a4)
	addw	a5,a5,a3
	beq	a5,zero,.L144
.L130:
	ld	a5,232(s0)
	beq	a5,zero,.L134
	li	a3,-1
	amoadd.w.aqrl	a4,a3,0(a5)
	addw	a5,a4,a3
	bne	a5,zero,.L134
	ld	a0,256(s0)
	ld	a1,224(s0)
	beq	a0,zero,.L136
	ld	a5,0(a0)
	ld	a5,24(a5)
	jalr	a5
.L134:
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
.L144:
	.cfi_restore_state
	ld	a0,344(a0)
	ld	a1,312(s0)
	beq	a0,zero,.L132
	ld	a5,0(a0)
	ld	a5,24(a5)
	jalr	a5
	j	.L130
.L136:
	beq	a1,zero,.L134
	mv	a0,a1
	call	free
	j	.L134
.L132:
	beq	a1,zero,.L130
	mv	a0,a1
	call	free
	j	.L130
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
.L147:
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
	.uleb128 .L147-.LFB2471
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
