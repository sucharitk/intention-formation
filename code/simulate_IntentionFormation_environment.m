function out = simulate_IntentionFormation_environment(opts)
% SIMULATE_INTENTIONFORMATION_ENVIRONMENT  Supplementary Figure: the role of
% the environment.
%
%   out = SIMULATE_INTENTIONFORMATION_ENVIRONMENT
%   out = SIMULATE_INTENTIONFORMATION_ENVIRONMENT(opts)
%
%   Extends the toy simulation of Figure 1B into a grid. Columns vary
%   commitment precision, as in the main figure. Rows vary the structure of
%   the environment: the number of occasions on which the goal could be
%   pursued, holding the number of cue-relevant occasions fixed. The ratio of
%   cue-relevant to cue-irrelevant occasions therefore changes down the rows,
%   which is what Reviewer 4's comment asks to see.
%
%   WHY THIS MATTERS
%   ----------------
%   Cumulative goal attainment depends on the environment as well as on the
%   model. Two effects are visible in the figure and both are worth stating.
%
%   Baseline attainment rises steeply with the number of occasions, because
%   each additional occasion is a further chance to act. With a subjective
%   value of 0.25 and no specificity, attainment is .54 with two occasions,
%   .79 with four and .96 with eight. In a rich environment the goal is
%   attained almost regardless of how commitment is structured, so context
%   specificity has little left to contribute.
%
%   The predicted dip deepens and then shallows as occasions are added, and
%   moves rightward throughout. Writing the recursion in the form
%
%       1 - P(attained) = (1 - p_cued) * (1 - p_off)^(n_off)
%
%   shows why: the off-cue probability enters raised to the number of
%   cue-irrelevant occasions, so suppression is weighted by that number while
%   amplification is weighted by one. Adding irrelevant occasions therefore
%   increases the influence of suppression relative to amplification, which
%   both deepens the dip and requires greater specificity before it is
%   overcome. Beyond a certain point the baseline approaches one and the dip
%   is compressed against the ceiling.
%
%   OPTIONS
%     .n_states_list   occasions per environment, one per row
%                      (default [2 4 8])
%     .m_list          commitment precision, one per column (default [0 2 4])
%     .n_cued          number of cue-relevant occasions (default 1). Setting
%                      this above one produces the complementary figure, in
%                      which the number of RELEVANT occasions varies.
%     .cue_start       index of the first cue-relevant occasion (default 2)
%     .gammas          context specificity values (default 1:0.05:8)
%     .values          subjective values, one line per panel
%     .show_baseline   draw a dashed line at attainment under a pure goal
%                      intention (default false)
%     .beta            inverse temperature (default 1)
%     .savepath        if given, the figure is written here
%
%   OUTPUT
%     out.p_goal       nValues x nGammas x nStates x nM
%     out.baseline     nValues x nStates, attainment at gamma = 1
%     out.dip_depth, out.dip_at, out.recovers_by   nValues x nStates x nM

if nargin < 1, opts = struct(); end
d = struct('n_states_list', [2 4 8], ...
           'm_list',        [0 2 4], ...
           'n_cued',        1, ...
           'cue_start',     2, ...
           'gammas',        1:0.05:8, ...
           'values',        [0.05:0.1:0.25, 0.75:0.5:2], ...
           'show_baseline', false, ...
           'beta',          1, ...
           'savepath',      '');
fn = fieldnames(d);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}) || isempty(opts.(fn{i})), opts.(fn{i}) = d.(fn{i}); end
end

nS   = numel(opts.n_states_list);
nM   = numel(opts.m_list);
nV   = numel(opts.values);
nG   = numel(opts.gammas);
beta = opts.beta;

softmax_fn = @(a, b) exp(beta*a) ./ (exp(beta*a) + exp(beta*b));

% ---------------------------------------------------------- computation
p_goal   = nan(nV, nG, nS, nM);
baseline = nan(nV, nS);

for si = 1:nS
    n_states = opts.n_states_list(si);
    cued = opts.cue_start : min(opts.cue_start + opts.n_cued - 1, n_states);
    assert(~isempty(cued), ...
        'cue_start (%d) exceeds the number of states (%d).', ...
        opts.cue_start, n_states);

    for mi = 1:nM
        m = opts.m_list(mi);
        for vi = 1:nV
            value = opts.values(vi);
            for gi = 1:nG
                gamma = opts.gammas(gi);

                % Policy weight: amplified at cue-relevant occasions,
                % dampened at the rest.
                p_off = softmax_fn(value / gamma^m, 1);
                p_on  = softmax_fn(value * gamma,   1);

                % Cumulative attainment (Equation 7 of the main text).
                p = 0;
                for st = 1:n_states
                    if any(st == cued), pt = p_on; else, pt = p_off; end
                    p = p + (1 - p)*pt;
                end
                p_goal(vi, gi, si, mi) = p;
            end
        end
    end
    % Attainment with no specificity, i.e. a pure goal intention. Identical
    % across columns because at gamma = 1 the weight is one whatever m is.
    baseline(:, si) = p_goal(:, 1, si, 1);
end

% ---------------------------------------------------------- diagnostics
dip_depth   = nan(nV, nS, nM);
dip_at      = nan(nV, nS, nM);
recovers_by = nan(nV, nS, nM);
for si = 1:nS
    for mi = 1:nM
        for vi = 1:nV
            y = squeeze(p_goal(vi, :, si, mi));
            [mn, k] = min(y);
            dip_depth(vi, si, mi) = y(1) - mn;
            dip_at(vi, si, mi)    = opts.gammas(k);
            below = find(y < y(1));
            if ~isempty(below) && below(end) < nG
                recovers_by(vi, si, mi) = opts.gammas(below(end) + 1);
            end
        end
    end
end

out = struct('p_goal', p_goal, 'baseline', baseline, ...
             'dip_depth', dip_depth, 'dip_at', dip_at, ...
             'recovers_by', recovers_by, 'opts', opts);

% ------------------------------------------------------------- printing
fprintf('\nBaseline attainment at gamma = 1 (pure goal intention):\n');
fprintf('%14s', 'occasions');
fprintf('%8.2f', opts.values); fprintf('   <- subjective value\n');
for si = 1:nS
    fprintf('%14d', opts.n_states_list(si));
    fprintf('%8.3f', baseline(:, si)); fprintf('\n');
end

fprintf('\nDip depth and location, at the largest commitment precision (m = %g):\n', ...
    opts.m_list(end));
fprintf('%14s %10s %10s %12s\n', 'occasions', 'depth', 'at gamma', 'recovers by');
for si = 1:nS
    [dmax, vi] = max(dip_depth(:, si, end));
    fprintf('%14d %10.4f %10.2f %12.2f\n', opts.n_states_list(si), dmax, ...
        dip_at(vi, si, end), recovers_by(vi, si, end));
end
fprintf('\n');

% -------------------------------------------------------------- plotting
cols = value_colours(nV);

figure('Color', 'w', 'Position', [80 80 300*nM + 120, 240*nS + 80]);

for si = 1:nS
    for mi = 1:nM
        ax = subplot(nS, nM, (si-1)*nM + mi);
        hold(ax, 'on');
        for vi = 1:nV
            plot(ax, opts.gammas, squeeze(p_goal(vi, :, si, mi)), ...
                'LineWidth', 2.2, 'Color', cols(vi, :));
        end
        % Optional reference line at attainment under a pure goal intention.
        if opts.show_baseline
            for vi = 1:nV
                plot(ax, [opts.gammas(1) opts.gammas(end)], ...
                     [baseline(vi, si) baseline(vi, si)], '--', ...
                     'Color', cols(vi,:), 'LineWidth', 1.0);
            end
        end
        hold(ax, 'off');

        xlim(ax, [opts.gammas(1) opts.gammas(end)]);
        set(ax, 'FontSize', 11, 'Box', 'off');

        if si == 1
            title(ax, sprintf('m = %g', opts.m_list(mi)), 'FontWeight', 'bold');
        end
        if si == nS
            xlabel(ax, 'context specificity, \gamma');
        else
            set(ax, 'XTickLabel', []);
        end
        if mi == 1
            n_off = opts.n_states_list(si) - numel(opts.cue_start : ...
                    min(opts.cue_start + opts.n_cued - 1, opts.n_states_list(si)));
            ylabel(ax, {sprintf('%d occasions', opts.n_states_list(si)), ...
                        sprintf('(%d relevant : %d not)', opts.n_cued, n_off), ...
                        'P(goal attained)'});
        end
    end
end

if ~isempty(opts.savepath)
    try
        exportgraphics(gcf, opts.savepath, 'Resolution', 300);
    catch
        print(gcf, opts.savepath, '-dpng', '-r300');
    end
    fprintf('Figure written to %s\n', opts.savepath);
end

end
