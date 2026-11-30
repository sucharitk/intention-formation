function p = simulate_dalton_models(params, model)

switch model
    case 'PC'
        p = simulate_dalton_compression(params);
                
    case {'ACU', 'CA', 'SUP'}
        p = simulate_dalton(params, model);

    case 'LIM'
        % capacity limitation model
        p = simulate_dalton_capacity(params,model);
end

end