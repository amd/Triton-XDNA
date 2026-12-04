//===- NpuLoopInvariantCodeMotion.cpp ------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Triton's loop-invariant code motion (triton-licm), except that nothing is
// moved out of an scf.for unless its trip count is a constant of at least one.
//
// What is hoisted runs in front of the loop whether or not the loop runs. An
// NPU kernel may select its work with loops that run 0 or 1 times, a run-time
// flag as the trip count; hoisting out of such a loop saves nothing when it
// runs and adds its whole body when it does not.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"

#include <memory>

namespace {

using namespace mlir;

struct NpuLoopInvariantCodeMotionPass
    : public PassWrapper<NpuLoopInvariantCodeMotionPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NpuLoopInvariantCodeMotionPass)

  StringRef getArgument() const final { return "npu-licm"; }
  StringRef getDescription() const final {
    return "triton-licm, moving nothing out of an scf.for that may run no "
           "iteration";
  }

  DenseMap<LoopLikeOpInterface, bool> isLoopMemoryEffectFreeOrOnlyRead;

  static bool isLICMDisabled(LoopLikeOpInterface loopLike) {
    auto loopMD = loopLike->getAttrOfType<LLVM::LoopAnnotationAttr>(
        LLVM::LoopAnnotationAttr::name);
    if (!loopMD)
      return false;
    auto licmMD = loopMD.getLicm();
    if (!licmMD)
      return false;
    auto disable = licmMD.getDisable();
    return disable && disable.getValue();
  }

  // The rule this pass adds to triton-licm.
  static bool mayRunNoIteration(LoopLikeOpInterface loopLike) {
    auto forOp = dyn_cast<scf::ForOp>(loopLike.getOperation());
    if (!forOp)
      return false;
    std::optional<APInt> trips = forOp.getStaticTripCount();
    return !trips || trips->isZero();
  }

  static bool isMemoryEffectFreeOrOnlyRead(Operation *op) {
    std::optional<SmallVector<MemoryEffects::EffectInstance>> effects =
        getEffectsRecursively(op);
    if (!effects)
      return false;
    return llvm::all_of(*effects,
                        [&](const MemoryEffects::EffectInstance &effect) {
                          return isa<MemoryEffects::Read>(effect.getEffect());
                        });
  }

  void runOnOperation() override {
    // Innermost loops first: what leaves an inner loop may then leave the
    // outer one.
    getOperation()->walk([&](LoopLikeOpInterface loopLike) {
      if (isLICMDisabled(loopLike) || mayRunNoIteration(loopLike))
        return;
      moveLoopInvariantCode(
          loopLike.getLoopRegions(),
          [&](Value value, Region *) {
            return loopLike.isDefinedOutsideOfLoop(value);
          },
          [&](Operation *op, Region *) {
            if (!isa<triton::LoadOp>(op))
              return isSpeculatable(op) && isMemoryEffectFree(op);
            if (!isLoopMemoryEffectFreeOrOnlyRead.contains(loopLike))
              isLoopMemoryEffectFreeOrOnlyRead[loopLike] =
                  isMemoryEffectFreeOrOnlyRead(loopLike);
            return isMemoryEffectFreeOrOnlyRead(op) &&
                   isLoopMemoryEffectFreeOrOnlyRead[loopLike];
          },
          [&](Operation *op, Region *) {
            // A hoisted load is masked by lb < ub, as triton-licm does; a
            // load in another kind of loop stays.
            if (auto loadOp = dyn_cast<triton::LoadOp>(op)) {
              auto forOp = dyn_cast<scf::ForOp>(loopLike.getOperation());
              if (!forOp)
                return;
              IRRewriter rewriter(loopLike);
              Value cond = arith::CmpIOp::create(
                  rewriter, loopLike->getLoc(), arith::CmpIPredicate::slt,
                  forOp.getLowerBound(), forOp.getUpperBound());
              Value newMask = triton::getPredMask(
                  rewriter, loadOp.getPtr().getType(), loadOp.getMask(), cond);
              loadOp.getMaskMutable().assign(newMask);
            }
            loopLike.moveOutOfLoop(op);
          });
    });
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createNpuLoopInvariantCodeMotionPass() {
  return std::make_unique<NpuLoopInvariantCodeMotionPass>();
}
