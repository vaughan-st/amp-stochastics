clear all
clc

%%To evolve the skill distributions of tennis players using observed wins
%%and losses in mathcups of players.

%Entering the win-loss data.

%y_win = [1,1,1,2,2,2];
%y_lose = [2,2,2,3,3,3];

%Y = [y_win; y_lose]';
Y = readmatrix("match_data.txt");

T = length(Y(:,1));

%Defining the number of players, M, and the number of possible skills, S.
M = 3;
S = 4;
k = 3;

%Defining the initial skill distributions for the players. In particular,
%assuming that each player has a uniform distribution over the set of
%skills.

p_0 = (1/(S^M))*ones(S^M,1);

%Defining the h value for the transition matrix.
h = 0.01;

%Generating the individual probability transition matrix for each player's
%random skill evolution in each time step.

P = diag((1-h).*ones(S,1)) + diag([h; (h/2).*ones(S-2,1)],1) + diag([(h/2).*ones(S-2,1); h],-1);

%Creating a map from the integers to the state space of skill tuples.

Z = [];

vector = zeros(1,S^M);

for j = 1:M

    value = 1;

    index = S^(M-j);
    for i = 1:S^M
        vector(i) = value;
        if mod(i,index) == 0
            value = value + 1;
        end
        if value == S + 1
            value = 1;
        end
    end
    Z = [Z;vector];
end

Z = Z';

%Generating the big P matrix, for determining transitions between each
%possible tuple of skills.

P_big = zeros(S^M,S^M);

for i = 1:S^M
    for j = 1:S^M
        P_big(i,j) = 1;
        for k = 1:M
            P_big(i,j) = P_big(i,j)*P(Z(i,k),Z(j,k));
        end
    end
end

%Creating a map from the integers to every win-lose pair of players.

X = zeros(M*(M-1),2);

vector = [];

for i = 1:M
    vector = [vector, i*ones(1,M-1)];
end

X(:,1) = vector';


counter = 1;

for i = 1:M*(M-1)
    if X(i,1) ~= counter
        X(i,2) = counter;
        counter = counter + 1;
    else
        counter = counter + 1;
        X(i,2) = counter;
        counter = counter + 1;
    end
    if counter > M
        counter = 1;
    end
end

%Generating the O matrix.

log_prob = @(x) 1/(1+exp(-k*x));

O = zeros(S^M,M*(M-1));

for i = 1:S^M
    for j = 1:M*(M-1)
        O(i,j) = log_prob(Z(i,X(j,1))-Z(i,X(j,2)));
    end
end

%Running the forward algorithm on the data.

%Generating alpha_1.

alpha = zeros(S^M,T);

j_y1 = 0;

for i = 1:M*(M-1)
    if X(i,1) == Y(1,1) && X(i,2) == Y(1,2)
        j_y1 = i;
    end
end

alpha(:,1) = p_0.*O(:,j_y1);

alpha(:,1) = (1/sum(alpha(:,1)))*alpha(:,1);


%Generating all the other alphas by the forward algorithm.

for t = 2:T

    j_y = 0;

    for i = 1:M*(M-1)
        if X(i,1) == Y(t,1) && X(i,2) == Y(t,2)
            j_y = i;
        end
    end

    alpha(:,t) = (alpha(:,t-1)'*P_big)'.*O(:,j_y);
    alpha(:,t) = (1/sum(alpha(:,t))*alpha(:,t));
end


%Calculating the marginal probability distributions for each player at time
%T.

Marg_T = zeros(M,S);

for i = 1:M
    for j = 1:S
        sum = 0;
        for m = 1:S^M
            if Z(m,i) == j
                sum = sum + alpha(m,T);
            end
            Marg_T(i,j) = sum;
        end
    end
end

%Calculating the expected skill of each player at each timestep to plot the
%evolution of skills over time.

skill_ev = zeros(M,T);

for t = 1:T

    Marg = zeros(M,S);

    for i = 1:M
        for j = 1:S
            sum = 0;
            for m = 1:S^M
                if Z(m,i) == j
                    sum = sum + alpha(m,t);
                end
                Marg(i,j) = sum;
            end
        end
    end

    for n = 1:S
        skill_ev(:,t) = skill_ev(:,t) + n*Marg(:,n);
    end

end

%Plotting the model skill evolutions of the players.

clear sum

figure;
skill_dist_0 = (sum(1:S)/S)*ones(M,1);

skill_ev = [skill_dist_0, skill_ev];

plot(0:T, skill_ev.', "Linewidth", 2);

title("Evolution of Players' Predicted Skills Over Time");
xlabel("Time, t");
ylabel("Expected Skill Level");
legendLabels = arrayfun(@(i) sprintf('Player %d', i), 1:M, 'UniformOutput', false);
legend(legendLabels, 'Location', 'southwest');
exportgraphics(gca, "2_skill_ev_constant_data_2_og_model.pdf")

%Plotting the final marginal probability distributions of  each player's
%skill.

% for i = 1:M
%     subplot(M, 1, i);
%     bar(1:S, Marg_T(i,:));
%     ylim([0 max(Marg_T(:))]);
%     title(sprintf("Player %d", i));
%     grid on
% end
% 
% sgtitle("Final Distributions of Players' Skills")

%Making a 3D array of the marginals at each time step.

% all_marg = zeros(M,S);
% 
% all_alpha = [p_0 alpha];
% 
% for t = 1:T+1
% 
%     Marg = zeros(M,S);
% 
%     for i = 1:M
%         for j = 1:S
%             sum = 0;
%             for m = 1:S^M
%                 if Z(m,i) == j
%                     sum = sum + all_alpha(m,t);
%                 end
%                 Marg(i,j) = sum;
%             end
%         end
%     end
% 
%     if t == 1
%         all_marg = Marg;
%     else
%         all_marg = cat(3, all_marg, Marg);
%     end
% 
% end
% 
% %Plotting the evolution of the skill distributions of each player over
% %time, at each timestep.
% 
% figure;
% for i = 1:M
%     for t = 1:T+1
%         ax = subplot(M, T+1, (i-1)*(T+1)+t);
%         bar(1:S, all_marg(i,:,t));
%         ylim([0 max(Marg_T(:))]);
%         if t == 1
%             title(sprintf("Player %d", i));
%         end
%         ax.XTickLabel =  [];
%         grid on
%     end
% end
% 
% sgtitle("Prob. Distributions of Players' Skills Over Time")
% 
% han = axes('Visible', 'off');
% han.XLabel.Visible = 'on';
% han.YLabel.Visible = 'on';
% xlabel(han, 'Each Timestep to T');
% ylabel(han, 'Players, and Their Prob. of Each Skill');
% exportgraphics(gcf, "1_1_filter_bar_plots.pdf")
% 
% 
% 
% 
