function p = transform_params(x, model, dataset_type, fix_gGI)
% TRANSFORM_PARAMS  Map unconstrained fitting parameters to model parameters.
%
%   p = TRANSFORM_PARAMS(x, model, dataset_type)
%   p = TRANSFORM_PARAMS(x, model, dataset_type, fix_gGI)
%
%   OUTPUT LAYOUT (unchanged, so no simulate_* function needs editing):
%
%     dataset_type ~= 'dalton':  p = [v, gamma_GI, gamma_II, theta]
%     dataset_type == 'dalton':  p = [v, gamma_GI, gamma_II, ...
%                                     v_nontarget, v_routine, theta]
%
%   where theta is m (ACU, SUP), lambda (LIM), tau (PC), or literal 0 (CA).
%   CA is padded with 0 so that it can share the ACU code paths inside the
%   simulate_* functions, where gamma^(-m) with m = 0 correctly reduces to
%   pure contextual association.
%
%   THE fix_gGI FLAG
%   ----------------
%   Setting fix_gGI true removes the context specificity of the
%   goal-intention condition from the free parameters, reducing every model
%   by one and so keeping the comparison symmetric. What it is fixed AT
%   depends on the dataset, because the two experiments in which it is used
%   differ in what is known about the baseline.
%
%   For Experiment 3 ('dalton_2') it is fixed at one, the theoretical
%   baseline: a goal intention names no context, so by Equation (5) the
%   policy weight is uniform across states.
%
%   For Experiment 1 ('masicampo') fixing it at one would contradict the
%   pilot data, which show the nominated route to be LESS accessible than
%   the alternative. Instead the RATIO of policy weights between the two
%   routes is fixed at the value implied by those pilot rates, and gamma_GI
%   is derived from it. Because the models differ in whether they dampen the
%   intended action away from its cue, the same ratio implies different
%   values of gamma_GI in different models -- which is the point: the
%   constraint is on the observable quantity the pilot measured, not on a
%   parameter value the pilot cannot speak to directly. See
%   FIXED_GAMMA_GI below and Supplementary Methods S2 for the derivation.

if nargin < 4 || isempty(fix_gGI), fix_gGI = false; end

% Numerically stable softplus.
softplus = @(z) max(z, 0) + log1p(exp(-abs(z)));

% ---- model-specific parameter, always last in the raw vector ---------
% Read first, because the pilot-derived constraint on gamma_GI depends on it.
switch model
    case {'ACU', 'SUP', 'LIM', 'PC', 'IR', 'IRa'}
        theta = softplus(x(end));
    case 'CA'
        theta = 0;      % CA is the m = 0 boundary case and has no such slot
    otherwise
        error('transform_params:unknownModel', 'Unknown model "%s".', model);
end

% ---- subjective value ------------------------------------------------
v = softplus(x(1));

% ---- context specificity ---------------------------------------------
if fix_gGI
    gamma_GI = fixed_gamma_GI(model, dataset_type, theta);
    gamma_II = softplus(x(2));
    j = 2;              % index of the last gamma-related slot in x
else
    gamma_GI = softplus(x(2));
    gamma_II = softplus(x(3));
    j = 3;
end
gamma = [gamma_GI, gamma_II];

% ---- Experiment 2 only: two further value parameters -----------------
if strcmp(dataset_type, 'dalton')
    v_low  = softplus(x(j+1));
    v_rout = softplus(x(j+2));
    prefix = [v, gamma, v_low, v_rout];
else
    prefix = [v, gamma];
end

p = [prefix, theta];

% Catches any future edit that desynchronises this function from
% get_num_params or from the simulate_* readers.
expected = numel(prefix) + 1;
assert(numel(p) == expected, 'transform_params:badLength', ...
    'Built %d parameters for %s/%s, expected %d.', ...
    numel(p), model, dataset_type, expected);

end


% =======================================================================
function g = fixed_gamma_GI(model, dataset_type, theta)
% FIXED_GAMMA_GI  Value at which gamma_GI is held under the reduced fits.
%
%   Experiment 1 ('masicampo'). Masicampo and Baumeister's pilot data give
%   the proportion of participants who spontaneously identified each route
%   in the absence of any intention: .45 for the nominated route (IMDb) and
%   .75 for the alternative (Wikipedia). Inverting the choice rule with
%   beta = 1 converts these into policy weights,
%
%       v*psi = 1 + logit(P),
%
%   giving 0.799 and 2.099, so their ratio is
%
%       r = 0.799 / 2.099 = 0.381,
%
%   independent of v, which cancels. Note that r is NOT .45/.75 = .60: the
%   choice rule is a softmax, so probabilities are not proportional to
%   policy weights.
%
%   Imposing that ratio then requires different values of gamma_GI in
%   different models, because they differ in the weight given to the
%   alternative route:
%
%     ACU, SUP  the alternative receives gamma^(-m), so the ratio is
%               gamma^(1+m) and gamma_GI = r^(1/(1+m))
%     CA, LIM,  the alternative receives 1, so the ratio is gamma itself
%     PC        and gamma_GI = r
%
%   All other datasets. gamma_GI is fixed at one, the theoretical baseline
%   for an intention that names no context.

R_PILOT = 0.381;    % see Supplementary Methods S2

switch dataset_type

    case 'masicampo'
        switch model
            case {'ACU', 'SUP'}
                % theta is m, the commitment precision, and is non-negative,
                % so the exponent lies in (0, 1] and g in [R_PILOT, 1).
                g = R_PILOT^(1/(1 + theta));
            case {'CA', 'LIM', 'PC'}
                g = R_PILOT;
            otherwise
                error('fixed_gamma_GI:unknownModel', ...
                    'Unknown model "%s".', model);
        end

    otherwise
        g = 1;
end

end
