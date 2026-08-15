def log_flattening_diagnostics(
    log_file,
    iteration,
    flattening_loss,
    mean_min_scale,
    flat_ratio,
):
    log_file.write(
        "[FlatGS iter={}] local_loss={:.8f} local_mean_min_scale={:.8f} "
        "local_min_to_mid_ratio={:.8f}\n".format(
            iteration,
            flattening_loss.detach().item(),
            mean_min_scale.item(),
            flat_ratio.item(),
        )
    )


def log_single_view_normal_diagnostics(log_file, iteration, normal_losses, strategy):
    mean_loss = normal_losses.mean().item() if normal_losses.numel() else 0.0
    log_file.write(
        "[PGSR-Normal iter={}] strategy={} mean_loss={:.8f}\n".format(
            iteration, strategy, mean_loss
        )
    )
