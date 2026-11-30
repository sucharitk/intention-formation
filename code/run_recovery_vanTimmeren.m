function rec = run_recovery_vanTimmeren(nSubjects, opts)
% RUN_RECOVERY_VANTIMMEREN  Parameter recovery for ACU in the Experiment 5 design.
%
%   rec = RUN_RECOVERY_VANTIMMEREN(nSubjects)
%   rec = RUN_RECOVERY_VANTIMMEREN(nSubjects, opts)
%
%   WHAT THIS DOES, AND WHY
%   -----------------------
%   Reviewers 1 and 4 both ask whether the data actually identify each ACU
%   parameter separately, or whether the model is flexible enough that
%   different parameter combinations produce indistinguishable behaviour.
%   The standard way to answer that is parameter recovery: invent a set of
%   "participants" whose true parameter values we know, generate data from
%   them using the model, then fit the model to that data and ask how well
%   the estimates match the values we started from. If recovery is good,
%   the design can in principle pin the parameters down. If it is poor, it
%   tells us the parameters are not separately identifiable from data of
%   this kind -- which is a real and reportable limitation rather than a
%   flaw in the fitting code.
%
%   The simulation deliberately mirrors the real Experiment 5 analysis as
%   closely as possible: the same task structure (four stimulus types
%   crossed with goal versus implementation intentions), the same number of
%   trials per cell, the same regularised objective, the same optimiser
%   settings and constraints. Recovery measured under a more generous setup
%   than the real analysis would be misleading.
%
%   INPUTS
%     nSubjects  number of synthetic participants (default 30, matching the
%                real sample after the original authors' exclusions)
%     opts       optional struct:
%       .trials_per_cell  observations behind each proportion (default 32,
%                         = 4 blocks x 4 repeats x 2 stimuli, as assumed in
%                         negloglik.m)
%       .true_params      nSubjects x 4 matrix of true values on the
%                         INTERPRETABLE scale [v, gamma_GI, gamma_II, m].
%                         If supplied, these are used instead of drawing
%                         from ranges. Strongly recommended: pass the
%                         parameters actually estimated from the real data,
%                         so recovery is assessed in the region of
%                         parameter space the real participants occupy.
%                         Recovery correlations are inflated when true
%                         values are drawn from an artificially wide range.
%       .ranges           4x2 matrix of [min max] per parameter, used only
%                         when .true_params is empty
%       .nStarts          optimiser restarts per synthetic subject
%                         (default 5). The real pipeline uses a single
%                         fixed start; running more here separates "the
%                         parameters are not identifiable" from "the
%                         optimiser sometimes fails", and the function
%                         reports how often the extra starts helped.
%       .plot             draw recovery scatter plots (default true)
%       .seed             random seed (default 20260825)
%
%   OUTPUT (struct rec)
%     .true, .recovered     nSubjects x 4, interpretable scale
%     .r_pearson, .r_spearman, .bias    per parameter
%     .s_true, .s_recovered             the composite suppression quantity
%                                       s = m * log(gamma_II); see below
%     .frac_extreme_cells   proportion of synthetic subjects with at least
%                           one cell at 0 or 1 before clamping
%     .n_at_bound           how many fits ended with m at the upper bound
%     .frac_helped_by_multistart
%
%   DEPENDENCIES: simulate_dataset / simulate_vanTimmeren, transform_params,
%   negloglik, negloglik_regularized, get_num_params.

% ---------------------------------------------------------------- setup
if nargin < 1 || isempty(nSubjects), nSubjects = 30; end
if nargin < 2, opts = struct(); end

defaults = struct( ...
    'trials_per_cell', 4*4*2, ...
    'true_params',     [], ...
    'ranges',          [], ...
    'nStarts',         5, ...
    'plot',            true, ...
    'seed',            20260825);
fn = fieldnames(defaults);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}) || isempty(opts.(fn{i}))
        opts.(fn{i}) = defaults.(fn{i});
    end
end

% Ranges are only used if no true parameters were supplied. They are set
% wide enough to span the estimates reported for the real sample. Note that
% the values quoted in the manuscript are standard errors, not standard
% deviations, so the genuine between-participant spread is roughly sqrt(30)
% times wider than those figures suggest -- hence the fairly broad ranges.
if isempty(opts.ranges)
    opts.ranges = [ ...
        1.0  4.0;    % v         subjective value of the rewarded outcome
        0.9  1.5;    % gamma_GI  context specificity, goal intention
        1.2  6.0;    % gamma_II  context specificity, implementation intention
        0.5 10.0];   % m         commitment precision
end

model        = 'ACU';
dataset_type = 'vanTimmeren';
pnames       = {'v', '\gamma_{GI}', '\gamma_{II}', 'm'};
nTrials      = opts.trials_per_cell;

rng(opts.seed, 'twister');

% -------------------------------------------------- true parameter values
if isempty(opts.true_params)
    trueP = zeros(nSubjects, 4);
    for s = 1:nSubjects
        % Rejection sampling keeps gamma_GI < gamma_II, matching the
        % inequality constraint imposed during fitting. Without this,
        % some synthetic subjects would be unreachable by the fitter and
        % recovery would look artificially poor.
        while true
            draw = opts.ranges(:,1) + ...
                   (opts.ranges(:,2) - opts.ranges(:,1)) .* rand(4,1);
            if draw(2) < draw(3), break; end
        end
        trueP(s,:) = draw(:).';
    end
else
    trueP = opts.true_params;
    assert(size(trueP,2) == 4, ...
        'true_params must have 4 columns: [v gamma_GI gamma_II m].');
    nSubjects = size(trueP,1);
    fprintf('Using supplied true parameters for %d subjects.\n', nSubjects);
end

% --------------------------------------------------------- fitting setup
num_params = get_num_params(model, dataset_type);   % = 4 for ACU here
assert(num_params == 4, 'Expected 4 free parameters for ACU/vanTimmeren.');

% Reproduce the real pipeline's start point, bounds and constraint exactly.
x0_base = 0.5 * ones(num_params, 1);
x0_base(3) = 1;
ub = 30 * ones(num_params, 1);
A = zeros(1, num_params); A(2:3) = [1 -1];
b = -0.05;
fmin_opts = optimset('Display', 'off');

recP        = zeros(nSubjects, 4);
extreme     = false(nSubjects, 1);
helped      = false(nSubjects, 1);
at_bound    = false(nSubjects, 1);

fprintf('Recovering %s in the %s design: %d subjects, %d trials/cell, %d start(s)\n', ...
    model, dataset_type, nSubjects, nTrials, opts.nStarts);

for s = 1:nSubjects

    % ---- 1. generate data from known parameters ----------------------
    % simulate_vanTimmeren returns a 4 x 2 matrix of response
    % probabilities: rows are the four stimulus types (still valuable,
    % upvalued, still not valuable, devalued) and columns are the goal
    % versus implementation intention conditions.
    p_true = simulate_dataset(trueP(s,:), model, dataset_type);

    % Turn those probabilities into observed proportions by drawing the
    % actual number of trials. This is what makes the exercise a real
    % test: the fitter sees noisy proportions, exactly as it does with
    % real participants, not the underlying probabilities.
    counts = binornd(nTrials, p_true);
    d = counts / nTrials;

    % Record whether this subject landed at ceiling or floor anywhere
    % before clamping. These are the cells that carry no gradient and
    % that previously drove parameters to the bound, so it is worth
    % checking afterwards whether recovery is specifically worse for them.
    extreme(s) = any(d(:) == 0 | d(:) == 1);

    % Same clamping the real analysis applies in MAIN_SCRIPT.
    d(d == 1) = 0.999;
    d(d == 0) = 0.001;

    % ---- 2. fit the model back to the generated data -----------------
    % nTotalSubjects = 1 signals per-subject data, which is what
    % negloglik.m and negloglik_regularized.m expect for Experiment 5.
    fun = @(x) negloglik_regularized(x, model, d, dataset_type, 1);

    best_f = Inf; best_x = x0_base;
    for r = 1:opts.nStarts
        if r == 1
            x0 = x0_base;                          % the real pipeline's start
        else
            x0 = x0_base + 1.5 * randn(num_params, 1);
            if x0(2) >= x0(3) - 0.05                % repair the constraint
                lo = min(x0(2), x0(3));
                hi = max(x0(2), x0(3));
                x0(2) = lo - 0.05; x0(3) = hi;
            end
            x0 = min(x0, ub - 0.1);
        end

        try
            [xr, fr] = fmincon(fun, x0, A, b, [], [], [], ub, [], fmin_opts);
        catch
            continue      % a failed restart should not abort the run
        end

        if r == 1
            f_single = fr;
        end
        if fr < best_f - 1e-8
            best_f = fr; best_x = xr;
        end
    end

    if opts.nStarts > 1
        helped(s) = (f_single - best_f) > 1e-4;
    end

    recP(s,:)   = transform_params(best_x, model, dataset_type);
    at_bound(s) = any(abs(best_x(:) - ub) < 1e-3);

    if mod(s, 10) == 0, fprintf('  ... %d/%d\n', s, nSubjects); end
end

% ----------------------------------------------------------- diagnostics
rec.true      = trueP;
rec.recovered = recP;
rec.names     = pnames;

rec.r_pearson  = zeros(1,4);
rec.r_spearman = zeros(1,4);
rec.bias       = zeros(1,4);
for p = 1:4
    rec.r_pearson(p)  = corr(trueP(:,p), recP(:,p));
    rec.r_spearman(p) = corr(trueP(:,p), recP(:,p), 'Type', 'Spearman');
    rec.bias(p)       = mean(recP(:,p) - trueP(:,p));
end

% The composite suppression quantity.
%
% In the model, off-cue suppression enters as gamma^(-m), so how strongly
% behaviour is dampened away from the cue depends on m and gamma_II only
% through their combination m * log(gamma_II). Two participants with quite
% different m and gamma_II can therefore behave almost identically. If
% that is what is happening, m and gamma_II will each recover poorly while
% this composite recovers well -- which is a much more informative
% statement than "recovery was mediocre", because it says precisely what
% the data can and cannot tell us.
rec.s_true      = trueP(:,4) .* log(max(trueP(:,3), 1 + 1e-9));
rec.s_recovered = recP(:,4)  .* log(max(recP(:,3),  1 + 1e-9));
rec.r_s         = corr(rec.s_true, rec.s_recovered);

rec.frac_extreme_cells        = mean(extreme);
rec.n_at_bound                = sum(at_bound);
rec.frac_helped_by_multistart = mean(helped);
rec.extreme                   = extreme;
rec.at_bound                  = at_bound;

% Is recovery specifically worse for subjects with ceiling/floor cells?
if any(extreme) && any(~extreme)
    rec.r_pearson_clean   = arrayfun(@(p) corr(trueP(~extreme,p), recP(~extreme,p)), 1:4);
    rec.r_pearson_extreme = arrayfun(@(p) corr(trueP( extreme,p), recP( extreme,p)), 1:4);
else
    rec.r_pearson_clean   = nan(1,4);
    rec.r_pearson_extreme = nan(1,4);
end

% ------------------------------------------------------------- reporting
fprintf('\n--- Recovery summary (%d subjects) ---\n', nSubjects);
fprintf('%-12s %9s %9s %9s\n', 'parameter', 'r', 'rho', 'bias');
plain = {'v', 'gamma_GI', 'gamma_II', 'm'};
for p = 1:4
    fprintf('%-12s %9.3f %9.3f %9.3f\n', plain{p}, ...
        rec.r_pearson(p), rec.r_spearman(p), rec.bias(p));
end
fprintf('%-12s %9.3f\n', 'm*log(gII)', rec.r_s);

fprintf('\nsubjects with a ceiling/floor cell : %d (%.0f%%)\n', ...
    sum(extreme), 100*rec.frac_extreme_cells);
fprintf('fits ending at the upper bound     : %d\n', rec.n_at_bound);
if opts.nStarts > 1
    fprintf('fits improved by extra restarts    : %d (%.0f%%)\n', ...
        sum(helped), 100*rec.frac_helped_by_multistart);
end
if any(~isnan(rec.r_pearson_clean))
    fprintf('\nr excluding ceiling/floor subjects : ');
    fprintf('%.2f ', rec.r_pearson_clean); fprintf('\n');
    fprintf('r for ceiling/floor subjects only  : ');
    fprintf('%.2f ', rec.r_pearson_extreme); fprintf('\n');
end

% ------------------------------------------------------------- plotting
if opts.plot
    plot_recovery(rec, pnames);
end

end


% =======================================================================
function plot_recovery(rec, pnames)
% Scatter of true against recovered values, one panel per parameter plus
% one for the composite suppression quantity. Points on the diagonal mean
% perfect recovery; points forming a cloud mean the parameter is not
% identified. Subjects with a ceiling or floor cell are marked separately
% so it is easy to see whether they are driving any failure.

figure('Color', 'w', 'Position', [100 100 1100 240]);

for p = 1:5
    subplot(1, 5, p);
    if p <= 4
        t = rec.true(:,p); r = rec.recovered(:,p);
        ttl = sprintf('%s  (r = %.2f)', pnames{p}, rec.r_pearson(p));
    else
        t = rec.s_true; r = rec.s_recovered;
        ttl = sprintf('m\\cdotlog\\gamma_{II}  (r = %.2f)', rec.r_s);
    end

    lo = min([t; r]); hi = max([t; r]);
    pad = 0.05 * (hi - lo + eps);
    hold on
    plot([lo-pad hi+pad], [lo-pad hi+pad], 'k--', 'LineWidth', 1);
    ok = ~rec.extreme;
    scatter(t(ok),  r(ok),  32, [.20 .40 .70], 'filled', 'MarkerFaceAlpha', .65);
    scatter(t(~ok),  r(~ok),  32, [.20 .40 .70], 'filled', 'MarkerFaceAlpha', .65);
    % scatter(t(~ok), r(~ok), 44, [.85 .30 .20], 'o', 'LineWidth', 1.2);
    hold off

    axis square
    xlim([lo-pad hi+pad]); ylim([lo-pad hi+pad]);
    xlabel('true'); if p == 1, ylabel('recovered'); end
    title(ttl, 'FontWeight', 'normal');
    set(gca, 'FontSize', 10, 'Box', 'off');
end

% Red rings mark synthetic subjects that had at least one cell at ceiling
% or floor. If those are the points furthest from the diagonal, the
% limitation is in the data those subjects provide, not in the model.

end
