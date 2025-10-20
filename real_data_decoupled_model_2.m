clear all
clc

%%To evolve the skill distributions of tennis players using observed wins
%%and losses in mathcups of players and a decoupled model.

%Entering the win-loss data.

%y_win = [1,1,1,2,2,2];
%y_lose = [2,2,2,3,3,3];

%Y = [y_win; y_lose]';
Y_all = readmatrix("tennis_matches.csv");
Y = Y_all;

num_obs = length(Y(:,1));



%Defining the number of players, M, and the number of possible skills, S.
M = 499;
S = 200;

%Counting the number of time steps.
Time = 0;

index = 0;

for time = 1:num_obs
    if Y(time,1) > index
        index = Y(time,1);
        Time = Time + 1;
    end
end

%Defining the alpha array, for all timesteps.
alpha = zeros(M,S,Time);

%Defining the initial state of the alphas, at time zero.
alpha(:,:,1) = (1/S);

%Defining the h value for the transition matrix.
h = 0.001;

%Generating the individual probability transition matrix for each player's
%random skill evolution in each time step.
P = diag((1-h).*ones(S,1)) + diag([h; (h/2).*ones(S-2,1)],1) + diag([(h/2).*ones(S-2,1); h],-1);

%Running the decoupled approximation to model players skill distributions
%over time.

index = 0;

time = 1;

for a = 1:num_obs
    
    if Y(a,1) > index
        time = time + 1;
        %Evolving every player via the P matrix.
        for m = 1:M
            alpha(m,:,time) = alpha(m,:,time-1)*P^(Y(a,1) - index);
            %Normalising the alphas.
            alpha(m,:,time) = (1/sum(alpha(m,:,time)))*alpha(m,:,time);
        end
        index = Y(a,1);
    end

    %Make joint prob. matrix for winner and loser at time t by multiplying
    %their individual alphas together.
    joint_matrix = alpha(Y(a,2),:,time)'*alpha(Y(a,3),:,time);

    %Generate observation matrix for all possible pairs of skill levels.
    O = ones(S,S);

    k = 0.2;

    log_prob = @(x) 1/(1+exp(-k*x));

    for i = 1:S
        for j = 1:S
            O(i,j) = log_prob(i-j);
        end
    end

    %Taking the element-wise product of the joint matrix with O to produce
    %a new joint matrix.
    new_joint_matrix = joint_matrix.*O;

    %Remarginalising to produce updated alphas at time t for both players
    %who played in that time step.
    %For the winner:
    for i = 1:S
        marg_sum = 0;
        for j = 1:S
            marg_sum = marg_sum + new_joint_matrix(i,j);
        end
        alpha(Y(a,2),i,time) = marg_sum;
    end

    %For the loser:
    for i = 1:S
        marg_sum = 0;
        for j = 1:S
            marg_sum = marg_sum + new_joint_matrix(j,i);
        end
        alpha(Y(a,3),i,time) = marg_sum;
    end
    %Normalising the alphas.
    for m = 1:M
        alpha(m,:,time) = (1/sum(alpha(m,:,time)))*alpha(m,:,time);
    end
end

%Taking the expected value of player skill over time using the marginals of
%each player.
skill_ev = zeros(M,Time);

for t = 1:Time
    for m = 1:M
        exp_skill = 0;
        for s = 1:S
            exp_skill = exp_skill + s*alpha(m,s,t);
        end
        skill_ev(m,t) = exp_skill;
    end
end

best_player_id = find(skill_ev(:,Time) == (max(skill_ev(:,Time))));

players_id = sortrows(readtable("tennis_players.csv"),"ID");

best_player = players_id(best_player_id,2)

%Finding Ash Barty's (id = 38) skill rating.
Barty_skill = skill_ev(38,Time)








% %Plotting the expected skill evolution over time.
% figure;
% plot(1:Time, skill_ev.', "Linewidth", 0.5);
% 
% title("Evolution of Players' Predicted Skills Over Time");
% xlabel("Time, t");
% ylabel("Expected Skill Level");
% 
% exportgraphics(gca, "3_skill_ev_model_2.pdf")


