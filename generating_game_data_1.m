clear all
clc

%Using pre-determined skills for each player to generate matches played
%between different players.

%Generating the skills for each player.

M = 3;
T = 500;

ind_skills = [4 2 1];

skill_mat = ones(M,T);

for i = 1:M
    skill_mat(i,:) = ind_skills(i)*skill_mat(i,:);
end

%Generating random match-ups and outcomes for T timesteps.

Y = zeros(T,2);

pairs = nchoosek(1:M,2);

%Defining the logisitic function.

k = 3;

log_prob = @(x) 1/(1+exp(-k*x));

%Generating the results for T random matchups of the players.

for i = 1:T
    pair_index = randi([1 nchoosek(M,2)]);
    win_prob = log_prob(skill_mat(pairs(pair_index,1),i)-skill_mat(pairs(pair_index,2),i));
    random = rand;
    if random <= win_prob
        Y(i,1) = pairs(pair_index,1);
        Y(i,2) = pairs(pair_index,2);
    else
        Y(i,1) = pairs(pair_index,2);
        Y(i,2) = pairs(pair_index,1);
    end
end

writematrix(Y, "match_data");




























