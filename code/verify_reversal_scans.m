function results = verify_reversal_scans(opts)
% VERIFY_REVERSAL_SCANS  Which models can produce the observed reversals?
%
%   results = VERIFY_REVERSAL_SCANS
%   results = VERIFY_REVERSAL_SCANS(opts)
%
%   PURPOSE
%   -------
%   Experiments 2 and 3 both hinge on a reversal: the advantage of
%   implementation over goal intentions is positive with one intention and
%   negative with several. A model comparison based on aggregate fit answers
%   the question "which account fits best?", but a prior and more basic
%   question is "which accounts can produce this pattern at all?" A model
%   that cannot generate a reversal at any parameter values has been
%   falsified by the qualitative pattern, whatever its information criterion.
%
%   This function answers that question by exhaustive search. For each
%   candidate model it samples the parameter space widely, then refines the
%   most promising points with a local optimiser, and reports whether a
%   reversal was ever achieved and the largest one found.
%
%   It calls the same simulate_* functions used for fitting, so the results
%   are guaranteed consistent with the models as implemented rather than
%   with a separate reimplementation.
%
%   THE TWO CRITERIA
%   ----------------
%   Experiment 3 (Dalton & Spiller Study 2). The outcome is the difference
%   between target and nontarget accuracy, D. The reversal is D_II < D_GI in
%   the three-target condition. Observed: D_GI = .006, D_II = -.003.
%
%   Experiment 2 (Dalton & Spiller Study 1). The outcome is target-goal
%   pursuit. The reversal is that R = (pursuit under II) - (pursuit under GI)
%   is positive with one goal and negative with six. Observed: R(1) = +.21,
%   R(6) = -.05. Because a model might produce a reversal only for
%   vanishingly small R(1), the search additionally requires R(1) to exceed
%   a threshold, reported alongside the result.
%
%   OPTIONS
%     .n_random     random samples per model (default 20000)
%     .n_refine     best points passed to fmincon (default 20)
%     .min_R1       required one-goal effect in Experiment 2 (default 0.05)
%     .tol          magnitude below which a "reversal" is treated as
%                   numerical noise (default 1e-4)
%     .seed         default 20260828
%     .verbose      default true

if nargin < 1, opts = struct(); end
d = struct('n_random', 20000, 'n_refine', 20, 'min_R1', 0.05, ...
           'tol', 1e-4, 'seed', 20260828, 'verbose', true);
fn = fieldnames(d);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}), opts.(fn{i}) = d.(fn{i}); end
end
rng(opts.seed, 'twister');
models = {'ACU', 'CA', 'PC', 'LIM'};

results = struct();
results.exp3 = scan_exp3(models, opts);
results.exp2 = scan_exp2(models, opts);

if opts.verbose
    print_results(results, models, opts);
end

end


% =======================================================================
function out = scan_exp3(models, opts)
% Experiment 3: is D_II < D_GI attainable in the three-target condition?
%
% Parameter vector for dataset_type 'dalton_2' is
%   [v_go, gamma_GI, gamma_II, theta]
% where theta is m (ACU), 0 (CA), tau (PC) or lambda (LIM).

lb = [0.05, 0.20, 0.25, 0.00];
ub = [3.00, 8.00, 8.00, 15.0];

out = struct();
for mi = 1:numel(models)
    model = models{mi};
    isCA  = strcmp(model, 'CA');

    best_gap = -Inf;      % we want D_II - D_GI as negative as possible
    best_p   = [];
    n_hits   = 0;
    n_valid  = 0;

    for it = 1:opts.n_random
        p = lb + (ub - lb).*rand(1,4);
        if p(2) >= p(3) - 0.03, continue; end     % gamma_GI < gamma_II
        if isCA, p(4) = 0; end
        gap = exp3_gap(p, model);
        if ~isfinite(gap), continue; end
        n_valid = n_valid + 1;
        if gap < -opts.tol, n_hits = n_hits + 1; end
        if -gap > best_gap
            best_gap = -gap; best_p = p;
        end
    end

    % Local refinement from the best random points, minimising the gap.
    if ~isempty(best_p)
        o = optimset('Display','off');
        A = [0 1 -1 0]; b = -0.03;
        fun = @(x) exp3_gap(x, model);
        for r = 1:opts.n_refine
            x0 = best_p;
            if r > 1, x0 = min(max(best_p + 0.3*randn(1,4).*(ub-lb), lb), ub); end
            if x0(2) >= x0(3) - 0.03, continue; end
            if isCA, x0(4) = 0; end
            try
                lbr = lb; ubr = ub;
                if isCA, lbr(4) = 0; ubr(4) = 0; end
                [xr, fr] = fmincon(fun, x0, A, b, [], [], lbr, ubr, [], o);
            catch
                continue
            end
            if -fr > best_gap, best_gap = -fr; best_p = xr; end
        end
    end

    out.(model) = struct('best_reversal', best_gap, 'params', best_p, ...
        'n_hits', n_hits, 'n_valid', n_valid, ...
        'reversal_possible', best_gap > opts.tol);
end

end


function gap = exp3_gap(p, model)
% D_II - D_GI in the three-target condition. Negative means a reversal.
try
    pg = simulate_dalton_study2_allmodels(p, model);   % 2 x 2
catch
    gap = NaN; return
end
if ~all(isfinite(pg(:))), gap = NaN; return; end
gap = pg(2,2) - pg(2,1);      % row 2 = three targets; col 2 = II, col 1 = GI
end


% =======================================================================
function out = scan_exp2(models, opts)
% Experiment 2: is R(6) < 0 attainable while R(1) stays above a threshold?
%
% Parameter vector for dataset_type 'dalton' is
%   [v_targ, gamma_GI, gamma_II, v_nontarget, v_routine, theta]

lb = [0.05, 1.00, 1.05, 0.05, 0.05, 0.00];
ub = [3.00, 8.00, 8.00, 3.00, 3.00, 15.0];

out = struct();
for mi = 1:numel(models)
    model = models{mi};
    isCA  = strcmp(model, 'CA');

    best_rev = -Inf; best_p = []; best_R1 = NaN;
    n_hits = 0; n_valid = 0;

    for it = 1:opts.n_random
        p = lb + (ub - lb).*rand(1,6);
        if p(2) >= p(3) - 0.03, continue; end
        if isCA, p(6) = 0; end
        [R1, R6] = exp2_effects(p, model);
        if ~isfinite(R1) || ~isfinite(R6), continue; end
        n_valid = n_valid + 1;
        if R1 < opts.min_R1, continue; end
        if R6 < -opts.tol, n_hits = n_hits + 1; end
        if -R6 > best_rev
            best_rev = -R6; best_p = p; best_R1 = R1;
        end
    end

    % Refine: minimise R6 subject to a penalty enforcing R1 >= min_R1.
    if ~isempty(best_p)
        o = optimset('Display','off');
        A = [0 1 -1 0 0 0]; b = -0.03;
        fun = @(x) exp2_objective(x, model, opts.min_R1);
        for r = 1:opts.n_refine
            x0 = best_p;
            if r > 1, x0 = min(max(best_p + 0.3*randn(1,6).*(ub-lb), lb), ub); end
            if x0(2) >= x0(3) - 0.03, continue; end
            if isCA, x0(6) = 0; end
            try
                lbr = lb; ubr = ub;
                if isCA, lbr(6) = 0; ubr(6) = 0; end
                [xr, ~] = fmincon(fun, x0, A, b, [], [], lbr, ubr, [], o);
            catch
                continue
            end
            [R1r, R6r] = exp2_effects(xr, model);
            if isfinite(R6r) && R1r >= opts.min_R1 && -R6r > best_rev
                best_rev = -R6r; best_p = xr; best_R1 = R1r;
            end
        end
    end

    out.(model) = struct('best_reversal', best_rev, 'R1_at_best', best_R1, ...
        'params', best_p, 'n_hits', n_hits, 'n_valid', n_valid, ...
        'reversal_possible', best_rev > opts.tol);
end

end


function [R1, R6] = exp2_effects(p, model)
% Target-goal pursuit advantage of II over GI, at one and six goals.
try
    pg = simulate_dataset(p, model, 'dalton');    % 2 x 2 x 2
catch
    R1 = NaN; R6 = NaN; return
end
if ~all(isfinite(pg(:))), R1 = NaN; R6 = NaN; return; end
R1 = pg(1,2,1) - pg(1,1,1);       % one goal,  targets, II - GI
R6 = pg(2,2,1) - pg(2,1,1);       % six goals, targets, II - GI
end


function f = exp2_objective(p, model, min_R1)
[R1, R6] = exp2_effects(p, model);
if ~isfinite(R1) || ~isfinite(R6), f = 1e6; return; end
f = R6 + 1e3*max(0, min_R1 - R1);
end


% =======================================================================
function print_results(results, models, opts)

fprintf('\n=================================================================\n');
fprintf(' Can each model produce the observed reversal?\n');
fprintf(' %d random samples per model, %d local refinements\n', ...
    opts.n_random, opts.n_refine);
fprintf('=================================================================\n');

fprintf('\nEXPERIMENT 3 (Dalton & Spiller Study 2)\n');
fprintf('Reversal = target-minus-nontarget accuracy LOWER under II than GI\n');
fprintf('with three targets. Observed: D_GI = .006, D_II = -.003.\n\n');
fprintf('%-5s %14s %12s %12s %12s\n', 'model', 'best reversal', 'hits', ...
    'valid draws', 'possible?');
for mi = 1:numel(models)
    r = results.exp3.(models{mi});
    fprintf('%-5s %14.6f %12d %12d %12s\n', models{mi}, r.best_reversal, ...
        r.n_hits, r.n_valid, tern(r.reversal_possible, 'YES', 'no'));
end

fprintf('\nEXPERIMENT 2 (Dalton & Spiller Study 1)\n');
fprintf('Reversal = target pursuit advantage of II over GI positive at one\n');
fprintf('goal and negative at six, with the one-goal effect required to\n');
fprintf('exceed %.2f. Observed: R(1) = +.21, R(6) = -.05.\n\n', opts.min_R1);
fprintf('%-5s %14s %12s %12s %12s\n', 'model', 'best reversal', 'R(1) there', ...
    'hits', 'possible?');
for mi = 1:numel(models)
    r = results.exp2.(models{mi});
    fprintf('%-5s %14.6f %12.4f %12d %12s\n', models{mi}, r.best_reversal, ...
        r.R1_at_best, r.n_hits, tern(r.reversal_possible, 'YES', 'no'));
end

fprintf(['\nA "no" means the model could not produce a reversal anywhere in the\n' ...
         'parameter space searched, so the qualitative pattern falsifies it\n' ...
         'independently of any comparison of fit. Values whose magnitude is\n' ...
         'below %g are treated as numerical noise rather than reversals.\n\n'], opts.tol);

end


function s = tern(c, a, b)
if c, s = a; else, s = b; end
end
