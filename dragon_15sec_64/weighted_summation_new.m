function data_2D = weighted_summation_new(weight_3D, loc, data)
    [~, m, n] = size(weight_3D);
    data_2D =loc*0;
    non_zero_data_ind = data ~= 0;
    normalized_weights = weight_3D ./ sum(weight_3D, 1);
    normalized_weights(~non_zero_data_ind) = 0;  % Set weights of zero-data positions to 0
    weighted_data = normalized_weights .* data;  
    data_2D = squeeze(sum(weighted_data, 1));  % Sum over the first dimension
end