function out = simulate_IntentionFormation_reliability(opts)
% SIMULATE_INTENTIONFORMATION_RELIABILITY  Main-text figure: cue reliability.
%
%   out = SIMULATE_INTENTIONFORMATION_RELIABILITY
%   out = SIMULATE_INTENTIONFORMATION_RELIABILITY(opts)
%
%   Columns vary commitment precision, as in Figure 1B. Rows vary the
%   reliability of the specified cue: the probability q that the occasion the
%   intention nominates actually arises.
%
%   THE TWO STEPS ARE KEPT SEPARATE
%   -------------------------------
%   Step 1 concerns the intention. Forming it sets a contextual association
%   psi over the states of the environment: the amplified value gamma at the
%   nominated state, and the dampened value gamma^(-m) everywhere else. The
%   per-state probability of pursuing the goal follows from psi. This step
%   involves the intention and the states only. Cue reliability plays no part
%   in it.
%
%   Step 2 concerns the environment. Reliability determines which states are
%   encountered, not what weight they carry. With probability q the nominated
%   state arises and the accumulation runs over all states; with probability
%   1-q it does not arise, and the accumulation runs over the remaining
%   states, whose weights are unchanged, because the intention was formed
%   either way. Expected attainment is the mixture of the two.
%
%   The nominated state failing to arise means exactly that: if dinner is
%   skipped there is no after-dinner occasion, so the environment offers one
%   fewer opportunity. This is the sense in which Experiment 1 manipulates
%   cue availability, where omitting the nominated route removed a state from
%   the environment.
%
%   The goal-intention baseline is also a mixture over q. Whether the
%   nominated state arises is a property of the environment and does not
%   depend on what intention was formed, so a goal intention faces the same
%   reduced set of states with probability 1-q. Holding the baseline fixed
%   while only the implementation intention lost a state would bias the
%   comparison in favour of specificity.
%
%   THE THRESHOLD RESULT
%   --------------------
%   As specificity grows, the dampened association tends to zero, so the
%   probability of acting at a non-nominated state tends to a floor that does
%   not depend on the value of the goal, because that value is multiplied by a
%   vanishing association. Writing B for attainment when every state
%   encountered carries an association of one, and A for attainment when every
%   state encountered carries that floor,
%
%       implementation intention -> q*1        + (1-q)*A_remaining
%       goal intention           -> q*B_full   + (1-q)*B_remaining
%
%   so specificity eventually raises attainment only if
%
%       q > q* = R / (1 + R),
%       R = (B_remaining - A_remaining) / (1 - B_full).
%
%   R has a plain reading: the numerator is how much better a goal intention
%   does than a very specific plan when the cue fails, and the denominator is
%   how much room a goal intention leaves for improvement. Because both B
%   terms rise with the value of the goal while A does not, the threshold
%   rises with value: with four states it runs from about .05 for the least
%   valued goal to about .97 for the most valued.
%
%   OPTIONS
%     .q_list      cue reliabilities, one per row (default [1 0.7 0.4])
%     .m_list      commitment precision, one per column (default [0 2 4])
%     .n_states    states in the environment (default 4)
%     .cued_state  index of the nominated state (default 2)
%     .gammas      context specificity values (default 1:0.05:8)
%     .values      subjective values, one line per panel
%     .show_baseline  draw a dashed line at attainment under a pure goal
%                     intention (default false)
%     .beta        inverse temperature (default 1)
%     .savepath    if given, the figure is written here
%
%   OUTPUT
%     out.p_goal    nValues x nGammas x nQ x nM, expected attainment
%     out.baseline  nValues x nQ, attainment under a pure goal intention
%     out.q_star    nValues x 1, the threshold derived above
%     out.psi       nGammas x nStates x nM, the associations set in Step 1

if nargin < 1, opts = struct(); end
d = struct('q_list',     [1 0.7 0.4], ...
           'm_list',     [0 2 4], ...
           'n_states',   4, ...
           'cued_state', 2, ...
           'gammas',     1:0.05:8, ...
           'values',     [0.05:0.1:0.25, 0.75:0.5:2], ...
           'show_baseline', false, ...
           'beta',       1, ...
           'savepath',   '');
fn = fieldnames(d);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}) || isempty(opts.(fn{i})), opts.(fn{i}) = d.(fn{i}); end
end

nQ = numel(opts.q_list);
nM = numel(opts.m_list);
nV = numel(opts.values);
nG = numel(opts.gammas);
n    = opts.n_states;
cued = opts.cued_state;
beta = opts.beta;

softmax_fn = @(d1, d2) exp(beta*d1) ./ (exp(beta*d1) + exp(beta*d2));

% The two environments the person may encounter. Reliability selects between
% them; it does not alter any association.
states_full      = 1:n;                     % nominated state arises
states_remaining = setdiff(1:n, cued);      % it does not

assert(n >= 2, 'The environment needs at least two states.');
assert(cued >= 1 && cued <= n, 'cued_state must index one of the states.');

% ---------------------------------------------------------- computation
p_goal   = nan(nV, nG, nQ, nM);
baseline = nan(nV, nQ);
psi_out  = nan(nG, n, nM);

for mi = 1:nM
    m = opts.m_list(mi);

    for gi = 1:nG
        gamma = opts.gammas(gi);

        % ---- STEP 1: contextual association set by forming the intention.
        % Dampened away from the nominated state, amplified at it. Does not
        % depend on cue reliability, which belongs to Step 2.
        psi = repmat(1/gamma^m, 1, n);
        psi(cued) = gamma;
        psi_out(gi, :, mi) = psi;

        for vi = 1:nV
            value = opts.values(vi);

            % Per-state probability of pursuing the goal rather than
            % continuing the routine, whose value is fixed at one.
            trans_prob = softmax_fn(value*psi, 1);

            % ---- STEP 2: accumulate over the states actually encountered.
            % The associations are the same in both cases; only the set of
            % states differs.
            P_cue_arises = accumulate(trans_prob, states_full);
            P_cue_fails  = accumulate(trans_prob, states_remaining);

            for qi = 1:nQ
                q = opts.q_list(qi);
                p_goal(vi, gi, qi, mi) = q*P_cue_arises + (1 - q)*P_cue_fails;
            end
        end
    end
end

% ---- goal-intention baseline -----------------------------------------
% At gamma = 1 the association is one at every state whatever m is, so a goal
% intention is a single curve. It is still a mixture over q, because the
% environment loses a state whether or not an intention nominated it.
for vi = 1:nV
    p1     = softmax_fn(opts.values(vi)*ones(1, n), 1);
    B_full = accumulate(p1, states_full);
    B_rem  = accumulate(p1, states_remaining);
    for qi = 1:nQ
        q = opts.q_list(qi);
        baseline(vi, qi) = q*B_full + (1 - q)*B_rem;
    end
end

% ---- threshold reliability -------------------------------------------
% As gamma grows the dampened association tends to zero, so the per-state
% probability tends to this floor, independent of the value of the goal.
p_floor = softmax_fn(0, 1);
A_rem   = accumulate(repmat(p_floor, 1, n), states_remaining);

q_star = nan(nV, 1);
for vi = 1:nV
    p1     = softmax_fn(opts.values(vi)*ones(1, n), 1);
    B_full = accumulate(p1, states_full);
    B_rem  = accumulate(p1, states_remaining);
    R      = (B_rem - A_rem) / (1 - B_full);
    q_star(vi) = R / (1 + R);
end

out = struct('p_goal', p_goal, 'baseline', baseline, 'q_star', q_star, ...
             'psi', psi_out, 'A_remaining', A_rem, 'p_floor', p_floor, ...
             'states_remaining', states_remaining, 'opts', opts);

% ------------------------------------------------------------- printing
fprintf('\n%d states; when the nominated state fails to arise, %d remain.\n', ...
    n, numel(states_remaining));
fprintf('Off-cue floor as specificity grows: %.4f\n', p_floor);
fprintf('Attainment from the remaining states at that floor: %.4f\n\n', A_rem);
fprintf('%8s %16s %10s\n', 'value', 'baseline (q=1)', 'q*');
for vi = 1:nV
    fprintf('%8.2f %16.4f %10.3f\n', opts.values(vi), baseline(vi, 1), q_star(vi));
end
fprintf(['\nSpecificity raises attainment above a goal intention only where cue\n' ...
         'reliability exceeds q*. The threshold rises steeply with the value of\n' ...
         'the goal: a strongly valued goal is already pursued at most available\n' ...
         'opportunities, so tying it to an occasion that may not arise forgoes\n' ...
         'more than it gains.\n\n']);

% -------------------------------------------------------------- plotting
cols = value_colours(nV);
figure('Color', 'w', 'Position', [80 80 300*nM + 120, 240*nQ + 80]);

for qi = 1:nQ
    for mi = 1:nM
        ax = subplot(nQ, nM, (qi-1)*nM + mi);
        hold(ax, 'on');
        for vi = 1:nV
            plot(ax, opts.gammas, squeeze(p_goal(vi, :, qi, mi)), ...
                'LineWidth', 2.2, 'Color', cols(vi,:));
        end
        % Optional reference line at attainment under a pure goal intention.
        if opts.show_baseline
            for vi = 1:nV
                plot(ax, [opts.gammas(1) opts.gammas(end)], ...
                     [baseline(vi,qi) baseline(vi,qi)], '--', ...
                     'Color', cols(vi,:), 'LineWidth', 1.0);
            end
        end
        hold(ax, 'off');

        xlim(ax, [opts.gammas(1) opts.gammas(end)]);
        set(ax, 'FontSize', 11, 'Box', 'off');
        if qi == 1
            title(ax, sprintf('m = %g', opts.m_list(mi)), 'FontWeight', 'bold');
        end
        if qi == nQ
            xlabel(ax, 'context specificity, \gamma');
        else
            set(ax, 'XTickLabel', []);
        end
        if mi == 1
            ylabel(ax, {sprintf('cue reliability q = %.2g', opts.q_list(qi)), ...
                        'P(goal)'});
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


% =======================================================================
function P = accumulate(trans_prob, states)
% Cumulative probability that the goal has been pursued by the end of the
% sequence, over the states actually encountered (Equation 7 of the main
% text). Takes the per-state probabilities as given: this function makes no
% decision about which association applies where.
P = 0;
for s = states
    P = P + (1 - P)*trans_prob(s);
end
end
