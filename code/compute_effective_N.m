function neff = compute_effective_N(dataset_type, nTotalSubjects, data)
% Effective number of independent observations feeding the (weighted)
% log-likelihood for one subject-block of data — mirrors the weights
% used inside negloglik.m / nll_dalton_study2.m exactly, so N and nll
% stay consistent. Called once per subject-loop iteration in
% fit_models_dataset.m and accumulated there.

switch dataset_type
    case 'masicampo'
        neff = nTotalSubjects * numel(data);

    case 'dalton'
        Neff(:,:,1) = [1 1; 6 6];
        Neff(:,:,2) = [5 5; 5 5];
        n_days = 5;
        neff = n_days * nTotalSubjects * sum(Neff(:));

    case 'dalton_2'
        % Gaussian likelihood on a per-subject difference score per
        % cell -> one effective observation per subject per cell
        neff = nTotalSubjects * numel(data);

    case 'vanTimmeren'
        num_trials = 4*4*2;
        neff = nTotalSubjects * num_trials * numel(data);
end
end