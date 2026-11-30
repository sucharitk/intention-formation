function [pi_c, pi_marg, info] = policy_compression_BA(Q, p_s, tau, opts)
% POLICY_COMPRESSION_BA  Self-consistent policy compression via Blahut-Arimoto.
%
%   [pi_c, pi_marg, info] = POLICY_COMPRESSION_BA(Q, p_s, tau)
%
%   Computes the policy that maximises expected value subject to a cost on
%   how much the policy depends on the state, following the policy
%   compression framework of Lai & Gershman (2021).
%
%   THE IDEA, IN WORDS
%   ------------------
%   A policy that does the same thing in every situation requires no
%   knowledge of which situation you are in. A policy that demands a
%   different action in every situation requires you to identify the
%   situation precisely. Policy compression treats that identification as
%   costly, and asks what the best policy is when the cost is charged.
%
%   The cost is the mutual information between states and actions, which
%   measures how far the state-specific policies depart from the agent's own
%   AVERAGE behaviour across states. That average -- the marginal action
%   distribution -- is the reference point the policy is compressed toward.
%
%   WHY THE MARGINAL CANNOT SIMPLY BE CHOSEN
%   ----------------------------------------
%   It is tempting to set the reference distribution by hand: uniform, or
%   biased toward some default like continuing a routine. But in the theory
%   the reference is not a separate assumption. It IS the agent's average
%   behaviour, so it depends on the very policy being computed. The two
%   quantities are defined in terms of each other:
%
%       pi(a|s)  proportional to  pi(a) * exp(tau * Q(s,a))
%       pi(a)    =  sum over s of  p(s) * pi(a|s)
%
%   The Blahut-Arimoto algorithm resolves this circularity by alternating.
%   Guess a marginal; compute the state-specific policies it implies;
%   recompute the marginal those policies actually produce; repeat until the
%   two agree. At the fixed point the policy is compressed toward exactly
%   the average behaviour it generates -- which is what the theory requires.
%
%   Substantively this is why compression produces perseveration (Gershman,
%   2020): actions taken often become cheap to take again, because they are
%   close to the agent's default, while rarely-used actions must be paid for
%   in information every time they are selected.
%
%   A WARNING ABOUT BIFURCATION
%   ---------------------------
%   Because frequently-chosen actions become cheaper, the iteration has a
%   rich-get-richer character, and below a critical value of tau the ONLY
%   self-consistent solution is total collapse: the marginal concentrates on
%   a single action and every state-specific policy follows it. This is not
%   a numerical failure. It is the theory's genuine prediction that under
%   sufficiently severe compression the agent abandons state-dependent
%   behaviour altogether.
%
%   For a two-action problem the threshold is approximately
%
%       tau* = log(1/w) / dQ
%
%   where dQ is the value advantage of the minority action in the states
%   where it is favoured, and w is the total state probability of those
%   states. With a single favoured state out of seven and an advantage of
%   0.08, tau* is about log(7)/0.08 = 24, and the transition is sharp:
%   at tau = 24.3 the marginal is exactly zero, at tau = 24.5 it is nonzero.
%
%   This matters enormously for fitting. Started below the threshold, the
%   model predicts probabilities of zero and one, the log-likelihood is
%   catastrophic, and the gradient with respect to tau is flat -- so the
%   optimiser cannot climb out. Any attempt to fit this model must either
%   start tau above the threshold or bound it there. Use
%   FIND_COMPRESSION_BIFURCATION (below) to locate it first.
%
%   INPUTS
%     Q     nStates x nActions matrix of action values
%     p_s   nStates x 1 vector of state probabilities or frequencies. These
%           are the weights defining "average behaviour", so they should
%           reflect how often each state actually occurs -- stimulus
%           frequencies in a detection task, visitation probabilities in a
%           sequential task -- NOT a uniform default unless the design
%           really is uniform.
%     tau   inverse compression parameter. Small tau means heavy
%           compression (behaviour collapses toward the marginal); large tau
%           means little compression (behaviour approaches greedy).
%     opts  optional struct:
%           .max_iter  default 5000
%           .tol       convergence tolerance on the marginal, default 1e-12
%           .damp      update damping in (0,1], default 1. Values below 1
%                      slow the iteration and can prevent overshoot, but do
%                      NOT prevent a genuine bifurcation.
%           .floor     minimum marginal probability, default 0. A positive
%                      floor removes the absorbing zero and keeps the
%                      likelihood finite, but note that it changes the model
%                      rather than merely stabilising it, so if used it must
%                      be reported.
%
%   OUTPUTS
%     pi_c     nStates x nActions compressed policy
%     pi_marg  1 x nActions self-consistent marginal
%     info     struct with fields:
%              .iterations, .converged
%              .mutual_information  I(S;A) in nats, the compression cost
%              .collapsed           true if the marginal concentrated on a
%                                   single action (see warning above)
%              .n_zero              number of actions with zero marginal
%
%   See also FIND_COMPRESSION_BIFURCATION.

if nargin < 4, opts = struct(); end
d = struct('max_iter', 5000, 'tol', 1e-12, 'damp', 1.0, 'floor', 0.0);
fn = fieldnames(d);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}), opts.(fn{i}) = d.(fn{i}); end
end

[nS, nA] = size(Q);
p_s = p_s(:);
assert(numel(p_s) == nS, 'p_s must have one entry per row of Q.');
p_s = p_s / sum(p_s);

% Start from the uniform marginal. Any strictly positive start converges to
% the same fixed point; starting from a distribution with a zero would fix
% that zero permanently, since it multiplies the policy.
pi_marg = ones(1, nA) / nA;

converged = false;
for it = 1:opts.max_iter

    % --- step 1: policies implied by the current marginal --------------
    % Work in logs for numerical stability. The marginal enters additively
    % here, which is what gives compression its perseverative character:
    % an action already common gets a head start in every state.
    logw = log(max(pi_marg, realmin)) + tau * Q;      % implicit expansion
    logw = logw - max(logw, [], 2);
    W = exp(logw);
    pi_c = W ./ sum(W, 2);

    % --- step 2: marginal those policies actually produce --------------
    new_marg = (p_s.' * pi_c);
    if opts.floor > 0
        new_marg = max(new_marg, opts.floor);
    end
    new_marg = new_marg / sum(new_marg);

    if opts.damp < 1
        new_marg = (1 - opts.damp) * pi_marg + opts.damp * new_marg;
    end

    if max(abs(new_marg - pi_marg)) < opts.tol
        pi_marg = new_marg;
        converged = true;
        break
    end
    pi_marg = new_marg;
end

% Recompute the policy at the final marginal so the two are consistent.
logw = log(max(pi_marg, realmin)) + tau * Q;
logw = logw - max(logw, [], 2);
W = exp(logw);
pi_c = W ./ sum(W, 2);

% Compression cost: I(S;A) = sum_s p(s) sum_a pi(a|s) log[pi(a|s)/pi(a)]
ratio = pi_c ./ max(pi_marg, realmin);
MI = sum(p_s .* sum(pi_c .* log(max(ratio, realmin)), 2));

n_zero = sum(pi_marg < 1e-10);
info = struct( ...
    'iterations',         it, ...
    'converged',          converged, ...
    'mutual_information', MI, ...
    'marginal',           pi_marg, ...
    'collapsed',          n_zero >= (nA - 1), ...
    'n_zero',             n_zero);

end


% =======================================================================
function [tau_star, tbl] = find_compression_bifurcation(Q, p_s, tau_range)
% FIND_COMPRESSION_BIFURCATION  Locate the collapse threshold in tau.
%
%   [tau_star, tbl] = FIND_COMPRESSION_BIFURCATION(Q, p_s, tau_range)
%
%   Scans tau and returns the smallest value at which the self-consistent
%   marginal remains non-degenerate, i.e. the point above which the model
%   still predicts state-dependent behaviour. Run this BEFORE attempting to
%   fit, and use the result to set the lower bound or starting value for
%   tau; below tau_star the likelihood is uninformative and flat.
%
%   tbl is a table-like matrix [tau, min_marginal, n_zero, collapsed] for
%   inspection and for plotting the transition.

if nargin < 3 || isempty(tau_range)
    tau_range = logspace(-1, 3, 200);
end

tbl = zeros(numel(tau_range), 4);
tau_star = NaN;

for i = 1:numel(tau_range)
    [~, pm, inf_i] = policy_compression_BA(Q, p_s, tau_range(i));
    tbl(i,:) = [tau_range(i), min(pm), inf_i.n_zero, double(inf_i.collapsed)];
    if isnan(tau_star) && ~inf_i.collapsed
        tau_star = tau_range(i);
    end
end

if isnan(tau_star)
    warning(['The marginal collapsed at every tau examined. Either widen ' ...
             'tau_range upward, or the value differences in Q are too ' ...
             'small relative to the state probabilities for state-dependent ' ...
             'behaviour to be sustainable under any degree of compression.']);
end

end
