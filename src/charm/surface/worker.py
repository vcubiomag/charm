def spherical_registration(m2m, hemi, n_workers):
    # Imported here to keep torch out of the process of the pipeline
    import torch
    from threadpoolctl import threadpool_limits

    from charm.surface import registration

    # The registrations run alongside the mesh, which uses every core. With a torch thread per core in each worker,
    # meshing took ten times longer. Half of the cores, shared by the workers, cost the registrations a few seconds.
    torch.set_num_threads(max(1, torch.get_num_threads() // (2 * n_workers)))
    # The conjugate gradient solves make thousands of small dot products, which OpenBLAS spreads over a thread per
    # core. With both hemispheres side by side, that made the registrations five times slower.
    with threadpool_limits(1, user_api="blas"):
        registration.spherical_registration(m2m, hemi)
