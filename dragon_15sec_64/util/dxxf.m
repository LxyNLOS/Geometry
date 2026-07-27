
function v=dxxf(u)

v = u([2:end 1],:) + u([end 1:end-1],:) - 2*u(:,:);
