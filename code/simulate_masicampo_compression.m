function pcomp = simulate_masicampo_compression(params)
% SIMULATE_MASICAMPO_COMPRESSION  Experiment 1 under policy compression.
%
%   Two states: an unnamed route (state 1) and the route the intention names
%   (state 2). Two actions: pursue the goal, continue the routine.
%
%   THE DEFAULT POLICY
%   ------------------
%   Policy compression pulls behaviour toward a default policy pi_0, so pi_0
%   has to be specified. Following Lai and Gershman (2021), the reference
%   distribution is the agent's own marginal distribution over actions. 
%

v     = params(1);
gamma = params(2:3);
tau   = params(end);

n_states   = 2;
cued_state = 2;
time_cond  = [2 1];      % 1: named route available.  2: named route omitted.

states = 1:n_states;


p0_pursue  = .5;
pi0        = [p0_pursue, 1 - p0_pursue];
log_pi0    = repmat(log(pi0), n_states, 1);

pcomp = zeros(2,2);

for n_time_cond = 1:2
    for int_cond = 1:2

        g = gamma(int_cond);

        % Contextual-association action values: the goal action is amplified
        % at the named route and left at baseline elsewhere; the routine
        % action carries a value of one throughout.
        Q = ones(n_states, 2);
        Q(states == cued_state, 1) = v * g;

        % Compressed policy (Equation 12 of the main text).
        logw = log_pi0 + tau*Q;
        logw = logw - max(logw, [], 2);        % stabilise before exponentiating
        w    = exp(logw);
        pi   = w ./ sum(w, 2);

        % Accumulate over the states this environment affords.
        p = pi(1,1);
        for t = 2:time_cond(n_time_cond)
            p = p + (1-p)*pi(t,1);
        end

        pcomp(n_time_cond, int_cond) = p;
    end
end

end