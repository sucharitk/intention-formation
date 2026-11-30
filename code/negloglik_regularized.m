function [obj, nll, z] = negloglik_regularized(x, model, data, dataset_type, ...
                                               nTotalSubjects, pr, fix_gGI)
% NEGLOGLIK_REGULARIZED  Penalised negative log-likelihood (MAP objective).
%
%   [obj, nll, z] = NEGLOGLIK_REGULARIZED(x, model, data, dataset_type, ...
%                                         nTotalSubjects, pr, fix_gGI)
%
%   Argument order matches the version previously in use: the prior struct is
%   in position 6 and the fix_gamma_GI flag in position 7. Both are optional.
%   The prior struct is now the vector form returned by get_priors, with fields
%   .mean, .sd and .names, rather than a struct of individually named
%   parameters; this is what allows the two extra value parameters of
%   Experiment 2 to be covered and the lengths to be checked automatically.
%
%   OUTPUTS
%     obj  the quantity to minimise: nll plus the prior penalty
%     nll  the PLAIN negative log-likelihood at x, for the information criteria
%     z    standardised distance of each raw parameter from its prior centre,
%          (x - mean)/sd. A large absolute value means the likelihood is pushing
%          somewhere the prior refuses to go; where the likelihood has no
%          interior optimum this indicates an estimate determined by the prior
%          rather than by the data.
%
%   Three outputs rather than one, because AIC and BIC are defined in terms of
%   the likelihood. Feeding the penalised objective into them makes them
%   something other than what they claim to be, and because models carry
%   different numbers of penalty terms it also tilts the comparison.
%
%   See also GET_PRIORS, NEGLOGLIK, FIT_MODELS_DATASET.

if nargin < 7 || isempty(fix_gGI), fix_gGI = false; end
if nargin < 6 || isempty(pr)
    pr = get_priors(model, dataset_type, fix_gGI);
end

x = x(:).';

assert(numel(x) == numel(pr.mean), 'negloglik_regularized:badLength', ...
    'Got %d parameters for %s/%s but %d priors.', ...
    numel(x), model, dataset_type, numel(pr.mean));

% ---- likelihood ------------------------------------------------------
nll = negloglik(x, model, data, dataset_type, nTotalSubjects, fix_gGI);

% ---- prior -----------------------------------------------------------
% Independent Gaussians on the unconstrained parameters. Constant terms are
% omitted, since they do not affect the argmin; the penalty is therefore
% comparable across models only up to those constants and should be used for
% diagnostics rather than as a model-comparison quantity.
z       = (x - pr.mean) ./ pr.sd;
penalty = 0.5 * sum(z.^2);

obj = nll + penalty;

% Keep a non-finite value from reaching fmincon, which would otherwise stop
% with an uninformative error. This can occur if a simulate_* function returns
% a probability outside (0,1) for extreme parameters.
if ~isfinite(obj)
    obj = 1e10;
end

end
