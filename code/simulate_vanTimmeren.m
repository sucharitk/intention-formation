function p_goal = simulate_vanTimmeren(params, model)

v_high = params(1);
v_low = 1;

switch numel(params)
    case 3
        gamma = [1 params(2)];
        m  = params(3);
    case 4
        gamma = params(2:3);
        m  = params(4);
end

softmax = @(d1,d2) exp(d1) ./ (exp(d1) + exp(d2));


% % 1: is NOGO is rewarded, 2 is GO is rewarded
% train_vals = [2 1 1 2]; % intention value at formation
% test_vals  = [2 2 1 1];  % intention value at test
% 
% N = numel(train_vals); % number of intentions

train_vals = [2 2 1 1 1 1 2 2];   % pairs share a test condition
test_vals  = [2 2 2 2 1 1 1 1];
N = numel(train_vals);

p_goal = zeros(N,2);

for cond = 1:2

    g = gamma(cond);
    psi = ones(N,2); % col1: NOGO, col2: GO

    j = 1:N; % all intentions

    for i = 1:N
        % for each intention

        for a = 1:2 % actions: NOGO and GO
            if a==train_vals(i)

                % amplify the action in current state
                psi(j==i, a) = psi(j==i,a) * g;

                % suppress the action in other states
                switch model
                    case {'ACU', 'CA'}
                        psi(j~=i, a) = psi(j~=i,a) /g^m;
                    case 'SUP'
                        psi(j~=i, a) = psi(j~=i,a) / (1 + m*(g-1));
                end

            end
        end

    end

    for i = 1:N
        if test_vals(i)==2
            % GO correct in the test phase
            p_goal(i,cond) = softmax(v_high * psi(i,2), v_low * psi(i,1));
        else
            % NOGO correct in the test phase
            p_goal(i,cond) = softmax(v_high * psi(i,1), v_low * psi(i,2));
        end
    end
end

p_goal = (p_goal(1:2:end,:) + p_goal(2:2:end,:)) / 2;

end