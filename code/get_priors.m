function pr = get_priors(model, dataset_type, fix_gGI)
% GET_PRIORS  Weakly-informative priors for every model and dataset.
%
%   pr = GET_PRIORS(model, dataset_type)
%   pr = GET_PRIORS(model, dataset_type, fix_gGI)
%
%   Returns pr.mean and pr.sd as row vectors aligned with the RAW
%   (pre-softplus) parameter vector, so that numel(pr.mean) equals
%   get_num_params(model, dataset_type, fix_gGI). pr.names labels each slot,
%   and pr.targets records the interpretable value each centre corresponds to,
%   for reporting.
%
%   ALL TUNABLE VALUES ARE IN THE CONFIGURATION BLOCK BELOW. Nothing outside
%   that block needs editing to change a prior.
%
%   WHY PRIORS ON EVERY MODEL, PARAMETER AND DATASET
%   ------------------------------------------------
%   Regularisation was originally applied only to Experiment 5, where
%   participants at ceiling or floor drove parameters to their bounds. The same
%   problem arises elsewhere. In Experiment 3, LIM's interference parameter is
%   unbounded: it enters only through the three-target condition, attenuating
%   context specificity by 1/(1 + lambda*(N-1)). As lambda grows, the
%   implementation-intention advantage approaches zero from above but can never
%   become negative, so with data favouring a negative value the likelihood is
%   monotone in lambda and the optimiser runs to whatever bound it is given.
%
%   Priors are applied to every parameter of every model on every dataset, for
%   two reasons. Selective application biases the comparison: because the
%   information criteria are computed from the plain likelihood at the penalised
%   estimates, a model fitted without a prior attains a slightly better
%   likelihood than one pulled away from its optimum. And a parameter left
%   unregularised can still run to a bound, which is why the two additional
%   value parameters of Experiment 2 are included.
%
%   WHERE A PRIOR CANNOT HELP
%   -------------------------
%   Where the likelihood has no interior optimum, a prior stops the runaway but
%   does not make the parameter identified: the estimate is then decided by the
%   prior rather than the data. Such cases show up as large standardised
%   distances in the third output of negloglik_regularized, and should be
%   described as prior-determined rather than estimated.
%
%   See also GET_NUM_PARAMS, TRANSFORM_PARAMS, NEGLOGLIK_REGULARIZED.

if nargin < 3 || isempty(fix_gGI), fix_gGI = false; end

% =====================================================================
% CONFIGURATION BLOCK -- edit here and nowhere else
% =====================================================================
%
% Centres are given in INTERPRETABLE units (the value of the parameter as it
% enters the model) and converted to the raw scale below. Widths are given
% directly in RAW units, because that is where the density is Gaussian.
%
% NOTE ON THE GAMMA OFFSET. Experiment 2 ('dalton') uses
% gamma = 1 + softplus(x), so gamma = 1 is the *boundary* of its parameter
% space and cannot be used as a prior centre: it would require a raw value of
% minus infinity. Its gamma_GI centre is therefore set just above one. The
% other datasets use gamma = softplus(x), where gamma = 1 is interior and gamma
% may fall below one. This is the only reason the two differ; it is a
% consequence of the parameterisation and not a substantive difference in
% belief. A side effect is that the same raw width covers a narrower range of
% gamma under the offset parameterisation (roughly 1.04 to 2.13 at one standard
% deviation, against 0.21 to 2.62 without it). Given how weak these priors are
% relative to the likelihood, we do not attempt to equalise them.
%
% NOTE ON EXPERIMENT 1 ('masicampo'). Pilot testing established that in the
% goal-intention condition participants preferred Wikipedia to the route
% nominated in the implementation-intention condition, so gamma_GI is expected
% to fall BELOW one. The centre below is nonetheless left at one, the
% theoretical baseline. This is deliberate: centring at one biases against the
% expected result, so obtaining gamma_GI < 1 despite it is stronger evidence
% than obtaining it under a prior that anticipated it. The pull is negligible
% in any case -- a true value of 0.5 sits 0.49 standard deviations from the
% centre and contributes about 0.12 to the objective, against a likelihood
% built on roughly a hundred observations. TO CHANGE IT, edit the
% 'masicampo' case below.

switch dataset_type
    
    case 'masicampo'                    % Experiment 1
        % gamma_offset = 0;               % gamma = softplus(x); may fall below 1
        cfg.gamma_GI = struct('target', .5, 'sd', 5);   % <-- Experiment 1 lives here
        cfg.gamma_II = struct('target', 1.50, 'sd', 5);

    case {'dalton', 'dalton_2', 'vanTimmeren'}    % Experiments 3, 4 and 5
        % gamma_offset = 0;
        cfg.gamma_GI = struct('target', 1.00, 'sd', 5);
        cfg.gamma_II = struct('target', 1.50, 'sd', 5);

    otherwise
        error('get_priors:unknownDataset', ...
            'Unknown dataset_type "%s".', dataset_type);
end

% Value parameters. Centred at one, meaning the goal is valued equally with
% the routine alternative, which is the neutral position. The width is
% generous because the scale differs across paradigms: the Experiment 5
% estimates averaged about 3.4, which lies well inside this prior.
cfg.v           = struct('target', 1.0, 'sd', 5);
cfg.v_nontarget = struct('target', 1.0, 'sd', 5);
cfg.v_routine   = struct('target', 1.0, 'sd', 5);

% Commitment precision: an exponent on gamma, hence dimensionless. Centred at
% 2, spanning roughly 0 to 10, which covers the Experiment 5 estimates.
cfg.m = struct('target', 1.5, 'sd', 6);

% Interference rate, entering as gamma/(1 + lambda*(N-1)). A value of 1
% already cuts context specificity to a third at three intentions, so the
% meaningful range is small. Centred at 0.5, reaching about 3.6 at two
% standard deviations, or an attenuation factor of 0.12 at three targets --
% permissive for a genuine effect, tight enough to restrain the monotone
% likelihood described above. A wider prior (say sd 3 centred at 0.69) reaches
% lambda of about 6 and constrains it noticeably less.
cfg.lambda = struct('target', 0.5, 'sd', 5);

% Compression precision. Near zero, behaviour collapses onto the default
% policy; large values recover the uncompressed policy. Centred at 1.
cfg.tau = struct('target', 1.0, 'sd', 5);


% =====================================================================
% END OF CONFIGURATION BLOCK
% =====================================================================

% Inverse softplus: the raw value softplus maps onto a given target.
inv_sp = @(p) log(expm1(p));

names = {}; mu = []; sd = []; tg = [];

    function add(label, c, offset)
        % Append one parameter, converting its interpretable centre to raw.
        net = c.target - offset;
        assert(net > 0, 'get_priors:centreAtBoundary', ...
            ['Prior centre for %s is %.4g, which with an offset of %g leaves ' ...
             'nothing for softplus to represent. The centre must lie strictly ' ...
             'above the offset.'], label, c.target, offset);
        names{end+1} = label;              %#ok<AGROW>
        mu(end+1)    = inv_sp(net);        %#ok<AGROW>
        sd(end+1)    = c.sd;               %#ok<AGROW>
        tg(end+1)    = c.target;           %#ok<AGROW>
    end

% ---- subjective value ------------------------------------------------
add('v', cfg.v, 0);

% ---- context specificity ---------------------------------------------
if ~fix_gGI
    add('gamma_GI', cfg.gamma_GI, 0);
end
add('gamma_II', cfg.gamma_II, 0);

% ---- Experiment 2 only: two further value parameters -----------------
% Order matters: transform_params reads these between gamma_II and the
% model-specific parameter.
if strcmp(dataset_type, 'dalton')
    add('v_nontarget', cfg.v_nontarget, 0);
    add('v_routine',   cfg.v_routine,   0);
end

% ---- model-specific parameter ----------------------------------------
switch model
    case {'ACU', 'SUP'}
        add('m', cfg.m, 0);
    case 'LIM'
        add('lambda', cfg.lambda, 0);
    case 'PC'
        add('tau', cfg.tau, 0);
    case 'CA'
        % None: CA is the m = 0 boundary case, and transform_params pads the
        % transformed vector with a literal zero.
    otherwise
        error('get_priors:unknownModel', 'Unknown model "%s".', model);
end

pr.names   = names;
pr.mean    = mu;
pr.sd      = sd;
pr.targets = tg;

% Guard against this function drifting out of step with get_num_params.
k_expected = get_num_params(model, dataset_type, fix_gGI);
assert(numel(pr.mean) == k_expected, 'get_priors:lengthMismatch', ...
    ['Built %d priors for %s/%s but get_num_params reports %d free ' ...
     'parameters. The two must agree.'], ...
    numel(pr.mean), model, dataset_type, k_expected);

end
