function results = verify_exp1_impossibility(opts)
% VERIFY_EXP1_IMPOSSIBILITY  Can any competitor produce the Experiment 1 crossover?
%
%   results = VERIFY_EXP1_IMPOSSIBILITY
%   results = VERIFY_EXP1_IMPOSSIBILITY(opts)
%
%   WHY THIS IS NOT A SEARCH
%   ------------------------
%   For Experiments 2 and 3 the question "can this model produce the observed
%   pattern anywhere in its parameter space?" has to be answered by scanning,
%   because the answer depends on the parameters. For Experiment 1 it does
%   not. The result is exact, and the scan below is a check on the
%   implementation rather than on the theory.
%
%   The argument. In CA, LIM and PC the policy weight is one everywhere
%   except on the intended action at its own cue, where it is gamma. Remove
%   the cued state from the environment and no surviving entry depends on
%   gamma at all. Since gamma is the only quantity that differs between the
%   goal-intention and implementation-intention conditions -- the load L is
%   one in both, and tau is shared -- the two conditions then have identical
%   policies, and therefore identical attainment.
%
%   So these three models do not merely predict a reduced benefit when the
%   nominated route is unavailable. They predict a difference of exactly
%   zero, at every parameter value. The observed impairment is outside what
%   they can generate, not merely unlikely under them.
%
%   ACU escapes this because gamma^(-m) appears on the intended action at
%   every OTHER state, including the surviving one, so the two conditions
%   differ there even when the cued state is gone.
%
%   WHAT THIS FUNCTION DOES
%   -----------------------
%   Samples the parameter space widely and records, for each model, the
%   largest difference between the two intention conditions in the
%   cue-omitted environment. For CA, LIM and PC this should be zero to
%   machine precision. Anything else indicates a bug in the simulate
%   function rather than a finding.
%
%   ONE LINE TO ADAPT
%   -----------------
%   The call to simulate_masicampo below assumes the output is indexed
%   [environment, intention_condition], with environment 2 being the one in
%   which the nominated route is omitted. Adjust EXTRACT_OMITTED to match
%   your function's output layout; everything else is generic.
%
%   OPTIONS
%     .n_random   parameter samples per model (default 20000)
%     .seed       default 20260921
%     .verbose    default true

if nargin < 1, opts = struct(); end
d = struct('n_random', 20000, 'seed', 20260921, 'verbose', true);
fn = fieldnames(d);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}), opts.(fn{i}) = d.(fn{i}); end
end
rng(opts.seed, 'twister');

models  = {'ACU', 'CA', 'PC', 'LIM'};
results = struct();

% Sampling ranges, deliberately wide: v, gamma_GI, gamma_II, theta.
% gamma_GI is allowed below one, as the pilot data for this experiment
% require, and gamma_II is drawn above it.
lo = [0.05, 0.10, 0.10, 0.00];
hi = [5.00, 3.00, 8.00, 15.0];

for mi = 1:numel(models)
    model = models{mi};

    best_abs   = 0;      % largest |II - GI| in the cue-omitted environment
    best_signed= 0;      % the signed value there, negative means impairment
    best_p     = [];
    n_valid    = 0;

    for it = 1:opts.n_random
        p = lo + (hi - lo).*rand(1, 4);
        if p(3) <= p(2), continue; end        % enforce gamma_GI < gamma_II

        % CA is the boundary case m = 0. transform_params enforces this in the
        % real fits; the sampler must do the same, or CA is run as ACU.
        if strcmp(model, 'CA'), p(4) = 0; end
        
        n_valid = n_valid + 1;

        try
            d_omit = extract_omitted(p, model);
        catch
            continue
        end
        if ~isfinite(d_omit), continue; end

        if abs(d_omit) > best_abs
            best_abs    = abs(d_omit);
            best_signed = d_omit;
            best_p      = p;
        end
    end

    results.(model) = struct( ...
        'max_abs_difference', best_abs, ...
        'signed_at_max',      best_signed, ...
        'params_at_max',      best_p, ...
        'n_valid',            n_valid, ...
        'can_differ',         best_abs > 1e-10);
end

if opts.verbose, print_results(results, models, opts); end

end


% =======================================================================
function d_omit = extract_omitted(p, model)
% Difference between intention conditions in the cue-omitted environment.
% Negative means implementation intentions do worse, which is the observed
% pattern.
%
% ADAPT THIS LINE to your simulate function's output layout.

P = simulate_masicampo_models(p, model);     % expected: [environment, condition]

% environment 2 = nominated route omitted; condition 2 = implementation
d_omit = P(2, 2) - P(2, 1);

end


% =======================================================================
function print_results(results, models, opts)

fprintf('\n=================================================================\n');
fprintf(' Experiment 1: can any model differentiate the two intention\n');
fprintf(' conditions when the nominated route is omitted?\n');
fprintf(' %d parameter samples per model.\n', opts.n_random);
fprintf('=================================================================\n\n');

fprintf('%-5s %20s %18s %10s\n', 'model', 'max |II - GI|', 'signed there', 'differs?');
fprintf('%s\n', repmat('-', 1, 58));
for mi = 1:numel(models)
    r = results.(models{mi});
    if r.can_differ, tag = 'YES'; else, tag = 'no'; end
    fprintf('%-5s %20.3e %18.4f %10s\n', models{mi}, ...
        r.max_abs_difference, r.signed_at_max, tag);
end

fprintf(['\nCA, PC and LIM should show a maximum of zero to machine\n' ...
         'precision. That is not a numerical accident: with the cued state\n' ...
         'removed, no surviving policy weight depends on gamma, so the two\n' ...
         'conditions are identical by construction. Only ACU can differ,\n' ...
         'because its off-cue term appears on the surviving state.\n' ...
         'A non-zero value for CA, PC or LIM indicates a bug in the\n' ...
         'simulate function, not a property of the account.\n\n']);

end
