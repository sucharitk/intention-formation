function k = get_num_params(model, dataset_type, fix_gGI)
if nargin < 3 || isempty(fix_gGI), fix_gGI = false; end

switch model
    case 'ACU', k = 4;
    case 'CA',  k = 3;
    case 'PC',  k = 4;
    case 'LIM', k = 4;
end

if strcmp(dataset_type, 'dalton')
    k = k + 2;          % v_nontarget and v_routine
end

% Fixing gamma_GI at its theoretical value removes one free parameter from
% every model, so the comparison stays symmetric.
if fix_gGI
    k = k - 1;
end
end