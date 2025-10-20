clear all
clc

%Using pre-determined skills for each player (one player has a skill level
%which changes deterministically) to generate matches played between
%different players.

%Generating the skills for each player.

M = 4;
S = 4;
T_frac = 125;
T = T_frac*S;

ind_skills = [4 10000 2 1];

skill_mat = ones(M,T_frac);

%Making player 1's skill increase over time, in integer steps.

for s = 1:S
    skill_mat_temp = ones(M,T_frac);

    for i = 1:M
        skill_mat_temp(i,:) = ind_skills(i);
    end

    for j = 1:T_frac
        skill_mat_temp(2,:) = s;
    end

    if s == 1
        skill_mat = skill_mat_temp;
    else
        skill_mat = [skill_mat skill_mat_temp];
    end
end

%Generating random match-ups and outcomes for T timesteps.

Y = zeros(T,2);

pairs = nchoosek(1:M,2);

%Defining the logisitic function.

k = 1;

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




























