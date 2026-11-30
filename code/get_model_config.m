function cfg = get_model_config(model, dataset_type)
% GET_MODEL_CONFIG  Per-model, per-dataset parameter layout, priors, starts.
%
%   Single source of truth for (a) how many raw parameters each model has,
%   (b) what each raw slot means, (c) the weakly-informative prior on each
%   slot, and (d) where the optimiser starts. Replaces get_num_params.m and
%   the hard-coded prior struct that used to sit inside
%   negloglik_regularized.m.
%
%   WHY THIS EXISTS
%   ---------------
%   Previously every model got the same ub = 20 and, where a prior was
%   applied at all, the same prior on x(4). But x(4) is an elasticity in
%   ACU, a rate in LIM, and a precision in PC -- three quantities on
%   completely different scales. A bound or prior that is weak for one is
%   crushing or censoring for another, so part of any AIC/BIC difference
%   reflected the penalty geometry rather than fit. Here each parameter
%   gets a prior chosen on its own scale.
%
%   PRIOR CONVENTION
%   ----------------
%   Parameters are fitted on an unconstrained ("raw") scale and mapped to
%   their psychological ranges by softplus inside transform_params.m. The
%   priors below are Gaussian ON THE RAW SCALE, which is what keeps the
%   objective smooth and unbounded. For readability the CENTRES are
%   specified in interpretable units and converted here via inverse
%   softplus; the WIDTHS are specified directly in raw units, because that
%   is where the density is actually Gaussian.
%
%   These priors are deliberately weak. Their job is to stop parameters
%   running away when a cell is at ceiling/floor and carries no gradient,
%   not to pull well-identified estimates around. Verify this per dataset
%   by comparing MAP and MLE estimates for subjects that are not at a
%   boundary: they should barely move.
%
%   OUTPUT FIELDS
%     cfg.names        1xk cell, name of each raw parameter slot
%     cfg.k            number of free raw parameters
%     cfg.prior_mean   1xk, prior centre on the RAW scale
%     cfg.prior_sd     1xk, prior sd on the RAW scale
%     cfg.x0           1xk, starting value (= prior centre)
%     cfg.gamma_offset 0 or 1; gamma = offset + softplus(x), see below
%
%   See also TRANSFORM_PARAMS, NEGLOGLIK_REGULARIZED, FIT_MODELS_DATASET.

is_dalton = strcmp(dataset_type, 'dalton');

% Inverse softplus: converts an interpretable target value into the raw
% value that softplus maps onto it. expm1 keeps this accurate for small
% targets, where log(exp(p)-1) would lose precision.
inv_softplus = @(p) log(expm1(p));

% Experiment 2 (Dalton & Spiller Study 1) uses gamma = 1 + softplus(x), so
% context specificity is constrained to >= 1 as the theory requires. The
% other datasets use gamma = softplus(x) and therefore permit gamma < 1,
% which lets the parameter absorb a prior preference for one of the two
% responses. That is a deliberate choice inherited from the original code,
% but note it conflates context specificity with response bias -- see the
% note at the foot of transform_params.m.
if is_dalton
    cfg.gamma_offset = 1;
    % Targets are specified as the softplus part, i.e. gamma - 1.
    gGI_target = 0.25;   % gamma_GI = 1.25
    gII_target = 0.75;   % gamma_II = 1.75
else
    cfg.gamma_offset = 0;
    gGI_target = 1.00;   % gamma_GI = 1.00, the theoretical null for a
                         % goal intention (no context specificity)
    gII_target = 1.50;   % gamma_II = 1.50, mildly specific
end

% ---- slots shared by every model -------------------------------------
names      = {'v', 'gamma_GI', 'gamma_II'};
prior_mean = [inv_softplus(1.0), inv_softplus(gGI_target), inv_softplus(gII_target)];
prior_sd   = [3, 2, 2];

% ---- Experiment 2 only: two extra value parameters --------------------
% Order matters: simulate_dalton.m reads params(4) as v_nontarget and
% params(5) as v_routine, so these must sit between gamma_II and the
% model-specific parameter in BOTH the raw and transformed vectors.
if is_dalton
    names      = [names, {'v_nontarget', 'v_routine'}];
    prior_mean = [prior_mean, inv_softplus(1.0), inv_softplus(1.0)];
    prior_sd   = [prior_sd, 3, 3];
end

% ---- model-specific final slot ---------------------------------------
switch model

    case {'ACU', 'SUP'}
        % Common suppression scale. Both models are parameterised by
        %
        %     s = -log psi_off(gamma_II)   with s >= 0
        %
        % i.e. the log of how far the intended action is suppressed
        % outside its cue, evaluated at the implementation-intention level
        % of context specificity. This is the same psychological quantity
        % in both models and therefore takes the same prior. Each model's
        % internal parameter (m) is recovered from s inside
        % transform_params.m.
        %
        % Reparameterising this way does not change either model: the map
        % between m and s is a bijection for a given gamma_II, so the set
        % of achievable policies is identical. Only the prior and the
        % geometry of the search space change.
        %
        % Centre s = 1.5 corresponds to psi_off ~ 0.22; sd 2 on the raw
        % scale spans roughly s in [0.2, 4], comfortably covering the
        % s ~ 2.7 implied by the previously reported ACU fits
        % (m = 3.70, gamma_II = 2.08).
        names      = [names, {'s'}];
        prior_mean = [prior_mean, inv_softplus(1.5)];
        prior_sd   = [prior_sd, 2];

    case 'LIM'
        % Interference rate. NOT an off-cue suppression parameter, so it
        % does not belong on the s scale and gets its own prior. lambda
        % enters as gamma_eff = gamma / (1 + lambda*(N-1)), so lambda = 1
        % already quarters the association strength at N = 4. The
        % meaningful range is roughly 0-3; the old shared prior (centre 6)
        % implied gamma_eff = gamma/19 and was badly misplaced.
        names      = [names, {'lambda'}];
        prior_mean = [prior_mean, inv_softplus(0.5)];
        prior_sd   = [prior_sd, 2];

    case 'PC'
        % Compression precision. tau -> 0 collapses the policy onto the
        % default pi0 (maximal compression); tau -> Inf recovers the
        % uncompressed contextual-association policy. Centre at 1, which
        % is neither extreme.
        names      = [names, {'tau'}];
        prior_mean = [prior_mean, inv_softplus(1.0)];
        prior_sd   = [prior_sd, 2];

    case 'CA'
        % No fourth parameter: CA is ACU with suppression switched off.
        % transform_params.m pads the transformed vector with a literal 0
        % so that the shared simulate_* code paths behave correctly.

    otherwise
        error('get_model_config:unknownModel', 'Unknown model "%s".', model);
end

cfg.names      = names;
cfg.k          = numel(names);
cfg.prior_mean = prior_mean;
cfg.prior_sd   = prior_sd;
cfg.x0         = prior_mean;   % start at the prior centre; fit_models_dataset
                               % jitters this across multiple restarts

% The linear inequality gamma_GI < gamma_II (imposed in fit_models_dataset)
% must be satisfiable at the start point, otherwise fmincon begins
% infeasible. Slots 2 and 3 are gamma_GI and gamma_II in every model.
assert(cfg.x0(2) < cfg.x0(3), ...
    'get_model_config:infeasibleStart', ...
    'Prior centres violate the gamma_GI < gamma_II constraint.');

end
