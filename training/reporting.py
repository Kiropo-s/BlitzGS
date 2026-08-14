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

