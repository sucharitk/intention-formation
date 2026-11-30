function results = fit_models_dataset(data, dataset_type, nTotalSubjects, opts_in)
% FIT_MODELS_DATASET  Fit and compare intention-formation models.
%
%   results = FIT_MODELS_DATASET(data, dataset_type, nTotalSubjects)
%   results = FIT_MODELS_DATASET(..., opts) with optional fields:
%
%       .models        cellstr, default {'ACU','CA','PC','LIM'}
%       .estimator     'map' for penalised maximum likelihood (default) or
%                      'mle' for plain maximum likelihood. Under 'map',
%                      weakly-informative priors from get_priors are applied
%                      to every parameter of every model; the information
%                      criteria are computed from the plain likelihood
%                      evaluated at the penalised estimates.
%       .fix_gamma_GI  fix context specificity of the goal-intention
%                      condition at 1 for every model (default false). See
%                      the note at the foot of this file.
%       .saturated     also report residual deviance against a saturated fit
%                      (default true)
%       .verbose       print the comparison table (default true)
%
%   REPORTING (added in response to Reviewer 4, comment 2)
%   ------------------------------------------------------
%     .k_per_fit  free parameters in a single fit
%     .k          free parameters in total. For aggregate fits this equals
%                 k_per_fit; for per-participant fits it is k_per_fit times
%                 the number of participants, because each participant has
%                 their own parameter set. Counting only k_per_fit would
%                 under-penalise complexity by a factor of the sample size.
%     .n_obs      effective number of observations entering the likelihood,
%                 as defined in compute_effective_N.m
%     .n_per_fit  observations behind a single fit. This is the n to report
%                 in tables, since k*log(n_per_fit) + deviance reproduces
%                 BIC exactly.
%     .n_cells    number of distinct data values the model must reproduce.
%                 The quantity to compare against k.
%     .df         n_cells - k
%     .nll        plain negative log-likelihood at the estimates
%     .deviance   -2 log L, i.e. 2*nll. This is the quantity Reviewer 4
%                 asked for: 2k + deviance = AIC and k*log(n) + deviance =
%                 BIC, so a reader can reconstruct both.
%     .G2, .G2_df residual deviance against a saturated fit, and its degrees
%                 of freedom (only if opts.saturated)
%     .AIC, .BIC  information criteria
%     .BIC_pooled the alternative BIC definition, for transparency
%     .max_prior_z, .n_prior_bound, .n_at_bound   estimation diagnostics
%
%   ON THE TWO BIC DEFINITIONS
%   --------------------------
%   BIC's penalty is k*log(n), so the value of n matters. Where every
%   participant is fitted separately, each participant's parameters are
%   estimated from that participant's own observations and nobody else's, so
%   the defensible group-level quantity is the sum of the per-participant
%   BICs, which equals k_total*log(n_per_fit) + 2*nll. The alternative treats
%   all parameters as jointly estimated from the pooled sample, giving
%   k_total*log(n_obs). With 30 participants and 256 observations each these
%   differ substantially -- log(256) = 5.55 against log(7680) = 8.95, so each
%   extra parameter costs 61% more under the pooled definition -- and the
%   difference was large enough to reverse which model BIC selected. The
%   per-participant definition is reported as BIC and the pooled one as
%   BIC_pooled. For aggregate fits the two coincide.
%
%   ON THE LIKELIHOOD USED FOR THE CRITERIA
%   ---------------------------------------
%   Under penalised estimation fmincon returns the MAP objective, which is
%   not a log-likelihood. AIC and BIC are defined in terms of the likelihood,
%   so the plain negative log-likelihood is re-evaluated at the estimate and
%   used for the criteria. Under plain maximum likelihood the two coincide,
%   so the re-evaluation is applied unconditionally. Note that using the
%   nominal parameter count with penalised estimates slightly over-penalises
%   complexity, since shrinkage makes the effective number of parameters
%   smaller than the nominal one; the direction is conservative.

% ------------------------------------------------------------------ setup
if nargin < 4, opts_in = struct(); end
def = struct('models', {{'ACU','CA','PC','LIM'}}, ...
             'estimator',    'map', ...
             'fix_gamma_GI', false, ...
             'saturated',    true, ...
             'verbose',      true);
fn = fieldnames(def);
for i = 1:numel(fn)
    if ~isfield(opts_in, fn{i}) || isempty(opts_in.(fn{i}))
        opts_in.(fn{i}) = def.(fn{i});
    end
end
models    = opts_in.models;
use_prior = strcmpi(opts_in.estimator, 'map');
assert(any(strcmpi(opts_in.estimator, {'map','mle'})), ...
    'fit_models_dataset:badEstimator', ...
    'opts.estimator must be ''map'' or ''mle''.');

% nTotalSubjects == 1 signals per-participant data; anything else means the
% data are already aggregated and there is a single fit.
if nTotalSubjects == 1
    nsub = size(data, 1);
else
    data = reshape(data, [1 size(data)]);
    nsub = 1;
end

fmin_opts = optimset('Display', 'off');

for mi = 1:numel(models)
    model = models{mi};
    if opts_in.verbose
        fprintf('Fitting %-4s on %s\n', model, dataset_type);
    end

    num_params = get_num_params(model, dataset_type, opts_in.fix_gamma_GI);

    if use_prior
        pr = get_priors(model, dataset_type, opts_in.fix_gamma_GI);
    else
        pr = [];
    end

    % ---- starting point, bounds and constraint -----------------------
    % Built once per model: they do not depend on the participant.
    x0 = 0.5 * ones(num_params, 1);
    ub = 30  * ones(num_params, 1);

    % The inequality gamma_GI < gamma_II applies only when gamma_GI is
    % estimated. With fix_gamma_GI it is held at 1 and slots 2 and 3 are
    % different quantities, so no linear constraint is imposed. Passing a
    % zero row with a negative bound would make the problem infeasible.
    if opts_in.fix_gamma_GI
        A = []; b = [];
    else
        A = zeros(1, num_params);
        A(2:3) = [1 -1];
        b = -0.05;
        x0(3) = 1;          % start gamma_II above gamma_GI
    end

    params_all = [];
    fits_all   = [];
    nll_all    = 0;
    nll_sat    = 0;
    N_obs      = 0;
    N_cells    = 0;
    fval       = zeros(nsub, 1);
    maxz       = nan(nsub, 1);
    at_bound   = false(nsub, 1);

    for s = 1:nsub
        d = squeeze(data(s,:,:,:));

        if use_prior
            fun = @(x) negloglik_regularized(x, model, d, dataset_type, ...
                                nTotalSubjects, pr, opts_in.fix_gamma_GI);
        else
            fun = @(x) negloglik(x, model, d, dataset_type, ...
                                nTotalSubjects, opts_in.fix_gamma_GI);
        end

        [xhat, fval(s)] = fmincon(fun, x0, A, b, [], [], [], ub, [], fmin_opts);

        p    = transform_params(xhat, model, dataset_type, opts_in.fix_gamma_GI);
        pred = simulate_dataset(p, model, dataset_type);

        params_all(s,:)   = p;      %#ok<AGROW>
        fits_all(s,:,:,:) = pred;   %#ok<AGROW>

        % The criteria require the plain likelihood. Under MAP this is not
        % the objective that was minimised, so re-evaluate at the estimate;
        % under MLE the two coincide.
        if use_prior
            [~, nll_pure, z_s] = negloglik_regularized(xhat, model, d, ...
                        dataset_type, nTotalSubjects, pr, opts_in.fix_gamma_GI);
            maxz(s) = max(abs(z_s));
        else
            nll_pure = negloglik(xhat, model, d, dataset_type, ...
                                nTotalSubjects, opts_in.fix_gamma_GI);
        end
        nll_all = nll_all + nll_pure;

        % An estimate resting on the hard bound is the symptom a prior is
        % meant to prevent. Under MAP this should not occur; if it does, the
        % prior on that parameter is too wide rather than the bound too low.
        at_bound(s) = any(abs(xhat(:) - ub(:)) < 1e-3);

        N_obs   = N_obs   + compute_effective_N(dataset_type, nTotalSubjects, d);
        N_cells = N_cells + numel(d);

        if opts_in.saturated
            nll_sat = nll_sat + local_saturated_nll(d, dataset_type, nTotalSubjects);
        end
    end

    % ---- complexity and sample size ----------------------------------
    k_total = num_params * nsub;
    n_per   = N_obs / nsub;

    AIC        = 2*k_total       + 2*nll_all;
    BIC        = k_total*log(n_per) + 2*nll_all;   % per-participant n
    BIC_pooled = k_total*log(N_obs) + 2*nll_all;   % pooled n

    r = struct();
    r.params        = params_all;
    r.fit           = fits_all;
    r.obj           = sum(fval);      % objective minimised, for convergence checks
    r.nll           = nll_all;
    r.deviance      = 2*nll_all;
    r.k_per_fit     = num_params;
    r.k             = k_total;
    r.n_obs         = N_obs;
    r.n_per_fit     = n_per;
    r.n_cells       = N_cells;
    r.df            = N_cells - k_total;
    r.AIC           = AIC;
    r.BIC           = BIC;
    r.BIC_pooled    = BIC_pooled;
    r.estimator     = lower(opts_in.estimator);
    r.max_prior_z   = maxz;
    r.n_prior_bound = sum(maxz > 3);          % NaN under MLE, so counts as 0
    r.n_at_bound    = sum(at_bound);

    if use_prior
        r.prior_names = pr.names;
    else
        r.prior_names = {};
    end

    if opts_in.saturated
        % Residual deviance: twice the gap between this model's
        % log-likelihood and that of a model reproducing the data exactly.
        % Zero means the fit is exact. Note that df = 0 permits an exact fit
        % but does not guarantee one -- the data must also lie within the
        % model's reachable set -- so G2 and df carry different information.
        r.G2    = 2*(nll_all - nll_sat);
        r.G2_df = N_cells - k_total;
    end

    results.(model) = r;
end

% ------------------------------------------------------- comparison table
if opts_in.verbose
    keys = fieldnames(results);
    aics = cellfun(@(kk) results.(kk).AIC, keys);
    bics = cellfun(@(kk) results.(kk).BIC, keys);

    fprintf('\n%s  (%s, %s)\n', upper(dataset_type), ...
        tern(opts_in.fix_gamma_GI, 'gamma_GI fixed at 1', 'gamma_GI free'), ...
        tern(use_prior, 'penalised ML', 'plain ML'));
    fprintf('%-5s %5s %8s %7s %5s %11s %9s %10s %10s %8s %8s\n', ...
        'model', 'k', 'n', 'cells', 'df', 'deviance', 'G2', ...
        'AIC', 'BIC', 'dAIC', 'dBIC');
    for i = 1:numel(keys)
        rr = results.(keys{i});
        if isfield(rr, 'G2'), g2 = rr.G2; else, g2 = NaN; end
        fprintf('%-5s %5d %8g %7d %5d %11.2f %9.2f %10.2f %10.2f %8.2f %8.2f\n', ...
            keys{i}, rr.k, rr.n_per_fit, rr.n_cells, rr.df, rr.deviance, g2, ...
            rr.AIC, rr.BIC, aics(i)-min(aics), bics(i)-min(bics));
    end
    fprintf(['(n is the number of observations behind a single fit, so that\n' ...
             ' 2k + deviance = AIC and k*log(n) + deviance = BIC.)\n']);

    if any(cellfun(@(kk) results.(kk).df, keys) <= 0)
        fprintf(['\nNOTE: at least one model has df <= 0, having as many free\n' ...
                 'parameters as there are data values to reproduce. Such a model\n' ...
                 'CAN fit the data exactly, though whether it does depends on\n' ...
                 'whether the data lie within its reachable set -- compare the G2\n' ...
                 'column. Differences among models with df <= 0 should not be read\n' ...
                 'as evidence of descriptive adequacy.\n']);
    end

    nb = cellfun(@(kk) results.(kk).n_at_bound, keys);
    if any(nb > 0)
        fprintf('\nWARNING: estimates resting on the upper bound: ');
        for i = 1:numel(keys)
            if nb(i) > 0, fprintf('%s (%d) ', keys{i}, nb(i)); end
        end
        fprintf(['\nUnder penalised estimation this indicates a prior that is too\n' ...
                 'wide for a parameter whose likelihood has no interior optimum;\n' ...
                 'narrow the prior rather than raising the bound.\n']);
    end

    if use_prior
        nz = cellfun(@(kk) results.(kk).n_prior_bound, keys);
        if any(nz > 0)
            fprintf('\nFits with a standardised prior distance above 3: ');
            for i = 1:numel(keys)
                if nz(i) > 0, fprintf('%s (%d) ', keys{i}, nz(i)); end
            end
            fprintf(['\nFor these the likelihood is pushing against the prior, so the\n' ...
                     'estimate is partly determined by the prior rather than the data.\n']);
        end
    end

    fprintf('\n');
end

end


% =======================================================================
function nll = local_saturated_nll(data, dataset_type, nTotalSubjects)
% Negative log-likelihood of a model reproducing the data exactly.
%
% IMPORTANT: this mirrors the weighting in negloglik.m and
% nll_dalton_study2.m. If either changes, change it here too, or the
% residual deviance will be wrong. A negative G2 is the symptom.

eps_val = 1e-12;
d = max(min(data, 1-eps_val), eps_val);

switch dataset_type
    case 'masicampo'
        w = nTotalSubjects;
        nll = -w * sum(d(:).*log(d(:)) + (1-d(:)).*log(1-d(:)));

    case 'vanTimmeren'
        w = nTotalSubjects * 4*4*2;
        nll = -w * sum(d(:).*log(d(:)) + (1-d(:)).*log(1-d(:)));

    case 'dalton'
        Neff(:,:,1) = [1 1; 6 6];
        Neff(:,:,2) = [5 5; 5 5];
        n_days = 5;
        w = n_days * nTotalSubjects * Neff(:);
        nll = -sum(w .* (d(:).*log(d(:)) + (1-d(:)).*log(1-d(:))));

    case 'dalton_2'
        % Mirrors nll_dalton_study2.m. The variance there is a fixed
        % constant, so a perfect fit leaves only the Gaussian normalising
        % term. Because that term is negative, the deviance for this dataset
        % is negative too; this is expected for a continuous density and is
        % not an error.
        var_group = [0.0002011, 0.0002025] / 2;
        nll = 0;
        for g = 1:2
            for c = 1:2
                nll = nll + 0.5*log(2*pi*var_group(g));
            end
        end

    otherwise
        nll = NaN;
end

end


function s = tern(c, a, b)
if c, s = a; else, s = b; end
end


% -----------------------------------------------------------------------
% NOTE ON opts.fix_gamma_GI
%
% Setting this true fixes the context specificity of the goal-intention
% condition at 1 for EVERY model, on the theoretical ground that a goal
% intention names no context and therefore, by Equation (5), leaves the
% policy weight at 1 in all states. It removes one free parameter from each
% model, so the comparison stays symmetric.
%
% Do not use it for Experiment 1 (masicampo). Pilot testing there
% established that participants forming only a goal intention preferred a
% route other than the one nominated in the implementation-intention
% condition, so gamma_GI is expected to fall below 1 and must be estimated.
%
% It requires the flag to be accepted and passed through by
% get_num_params.m, transform_params.m, negloglik.m,
% negloglik_regularized.m and get_priors.m.
% -----------------------------------------------------------------------
