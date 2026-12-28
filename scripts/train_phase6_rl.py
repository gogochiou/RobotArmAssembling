"""CLI entry point for Phase 6.2 pure-PyTorch Asymmetric PPO training."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rl.demo_collector import collect_spiral_demos, pretrain_actor_bc
from rl.networks import load_actor_checkpoint
from rl.trainer import AsymmetricPPOTrainer, PPOConfig, evaluate_policy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Phase 6 SE(3) Residual RL (Asymmetric PPO)")
    p.add_argument("--action-mode", choices=("pose6d", "vices10d"), default="vices10d")
    p.add_argument("--base-mode", choices=("compliant_axial", "zero", "spiral_compliant"), default="compliant_axial")
    p.add_argument("--curriculum-profile", choices=("rod_only", "generalist"), default="generalist")
    p.add_argument("--num-envs", type=int, default=12)
    p.add_argument("--num-steps", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=2_000_000)
    p.add_argument("--max-episode-steps", type=int, default=300)
    p.add_argument("--start-stage", type=int, default=None)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--ent-coef", type=float, default=0.0015)
    p.add_argument("--init-sigma", type=float, default=0.22)
    p.add_argument("--max-sigma", type=float, default=0.60)
    p.add_argument("--w-xy", type=float, default=None)
    p.add_argument("--w-peak", type=float, default=None)
    p.add_argument("--update-epochs", type=int, default=5)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--save-interval", type=int, default=50)
    p.add_argument("--promote-window", type=int, default=None)
    p.add_argument("--promote-sr", type=float, default=None)
    p.add_argument("--min-iters-per-stage", type=int, default=10)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--output-ckpt", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--init-actor", type=str, default=None)
    p.add_argument("--critic-warmup-iters", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--bc-warmstart", action="store_true")
    p.add_argument("--bc-episodes", type=int, default=8)
    p.add_argument("--bc-critic-warmup-iters", type=int, default=10)
    p.add_argument("--eval-only", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_envs >= 8:
        import torch

        torch.set_num_threads(1)
    if args.eval_only is not None:
        model, obs_cfg, action_cfg, meta = load_actor_checkpoint(args.eval_only, device="cpu")
        stage = int(meta.get("stage", 3)) if args.start_stage is None else int(args.start_stage)
        res = evaluate_policy(
            model,
            profile=args.curriculum_profile,
            stage=stage,
            action_mode=action_cfg.action_mode,
            base_mode=action_cfg.base_mode,
            num_episodes_per_kind=args.eval_episodes,
            max_episode_steps=args.max_episode_steps,
            obs_cfg=obs_cfg,
            action_cfg=action_cfg,
            seed=args.seed + 7777,
        )
        import json

        print(json.dumps(res, indent=2))
        return

    start_stage = 0 if args.start_stage is None else int(args.start_stage)

    run_name = f"{args.curriculum_profile}_{args.action_mode}"
    save_dir = args.save_dir or f"outputs/phase6_train/{run_name}"
    output_ckpt = args.output_ckpt or f"checkpoints/phase6/{run_name}.pt"

    num_envs = args.num_envs
    num_steps = args.num_steps
    total_steps = args.total_steps
    eval_interval = args.eval_interval
    eval_episodes = args.eval_episodes
    if args.smoke:
        num_envs = min(num_envs, 4)
        num_steps = min(num_steps, 64)
        total_steps = num_envs * num_steps * 2
        eval_interval = 0
        eval_episodes = 2

    ppo_cfg = PPOConfig(
        action_mode=args.action_mode,
        base_mode=args.base_mode,
        curriculum_profile=args.curriculum_profile,
        start_stage=start_stage,
        num_envs=num_envs,
        num_steps=num_steps,
        total_steps=total_steps,
        max_episode_steps=args.max_episode_steps,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        ent_coef=args.ent_coef,
        init_sigma=args.init_sigma,
        max_sigma=args.max_sigma,
        reward_w_xy=args.w_xy,
        reward_w_peak=args.w_peak,
        update_epochs=args.update_epochs,
        num_minibatches=args.num_minibatches,
        target_kl=args.target_kl if args.target_kl > 0 else None,
        eval_interval_iters=eval_interval,
        eval_episodes_per_kind=eval_episodes,
        save_interval_iters=args.save_interval,
        promote_window_override=args.promote_window,
        promote_success_override=args.promote_sr,
        min_iters_per_stage=args.min_iters_per_stage,
        log_dir=save_dir,
        output_ckpt=output_ckpt,
        device=args.device,
        seed=args.seed,
    )

    trainer = AsymmetricPPOTrainer(ppo_cfg)
    try:
        if args.resume is not None:
            trainer.load_resume(args.resume)
            print(f"[Resume] Loaded {args.resume} at step={trainer.global_step:,}, stage={trainer.curriculum.stage}")

        critic_warmup = int(args.critic_warmup_iters)
        if args.init_actor is not None and args.resume is None:
            import torch

            src_model, _, src_action_cfg, src_meta = load_actor_checkpoint(
                args.init_actor, device=trainer.device
            )
            if src_action_cfg.action_mode != args.action_mode:
                raise ValueError(
                    f"--init-actor action_mode mismatch: {src_action_cfg.action_mode!r} != {args.action_mode!r}"
                )
            trainer.model.load_actor_state_dict(src_model.actor_state_dict())
            with torch.no_grad():
                import math

                trainer.model.log_std.fill_(math.log(args.init_sigma))
            trainer._sync_rollout_model()
            if critic_warmup <= 0:
                critic_warmup = 8
            trainer._extra_metadata = {
                "init_method": "zero_init_curriculum_transfer",
                "init_actor_from": str(args.init_actor),
                "init_actor_step": int(src_meta.get("global_step", 0)),
                "init_actor_stage": int(src_meta.get("stage", 0)),
            }
            print(
                f"[InitActor] Loaded actor from {args.init_actor} "
                f"(src_stage={src_meta.get('stage')}, src_step={src_meta.get('global_step')}), "
                f"reset sigma={args.init_sigma:.2f}, Critic warm-up={critic_warmup} iters."
            )

        if args.bc_warmstart and args.resume is None:
            print(
                f"[BC] Collecting {args.bc_episodes} eps/kind from stateless Task-Frame spiral teacher "
                f"(profile={args.curriculum_profile}, stage={start_stage})..."
            )
            ds, teacher_stats = collect_spiral_demos(
                num_episodes_per_kind=args.bc_episodes,
                profile=args.curriculum_profile,
                stage=start_stage,
                action_mode=args.action_mode,
                base_mode=args.base_mode,
                max_episode_steps=max(args.max_episode_steps, 900),
                seed=args.seed,
            )
            bc_loss = pretrain_actor_bc(
                trainer.model,
                ds,
                epochs=35,
                lr=1e-3,
                device=trainer.device,
            )
            trainer._sync_rollout_model()
            pre_eval = evaluate_policy(
                trainer.model,
                profile=args.curriculum_profile,
                stage=start_stage,
                action_mode=args.action_mode,
                base_mode=args.base_mode,
                num_episodes_per_kind=max(args.eval_episodes, 8),
                max_episode_steps=args.max_episode_steps,
                obs_cfg=trainer.obs_cfg,
                action_cfg=trainer.action_cfg,
                seed=args.seed + 7777,
            )
            critic_warmup = args.bc_critic_warmup_iters
            trainer._extra_metadata = {
                "init_method": "bc_warmstart",
                "bc_teacher_stats": teacher_stats,
                "bc_samples": int(ds.states.shape[0]),
                "bc_mse": float(bc_loss),
                "pre_ppo_bc_eval": pre_eval,
            }
            print(
                f"[BC] teacher_sr={teacher_stats}, samples={ds.states.shape[0]}, "
                f"MSE={bc_loss:.5f}, pre_ppo_eval_sr={pre_eval['overall_success_rate']:.3f} "
                f"t={pre_eval['overall_mean_insert_time_s']:.2f}s "
                f"p95F={pre_eval['overall_p95_peak_force_500hz']:.1f}N; "
                f"freezing Actor for {critic_warmup} Critic warm-up iters."
            )

        summary = trainer.train(critic_warmup_iters=critic_warmup)
        print(
            f"[Done] {run_name}: steps={summary['global_step']:,}, "
            f"wall={summary['wall_time_s']:.1f}s, avg_sps={summary['avg_steps_per_sec']:.0f}, "
            f"final_stage={summary['final_stage']}, "
            f"eval_sr={summary['saved_eval']['overall_success_rate']:.3f}, "
            f"saved={summary['saved_ckpt']}"
        )
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
