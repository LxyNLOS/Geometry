function v=dxyb(u)

v = u([end 1:end-1],[end 1:end-1]) + u(:,:) - u([end 1:end-1],:)-u(:,[end 1:end-1]);
