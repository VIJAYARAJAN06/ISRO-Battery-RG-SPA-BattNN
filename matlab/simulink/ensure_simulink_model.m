function ok = ensure_simulink_model()
% ENSURE_SIMULINK_MODEL Ensures BattNN_Simulink_Architecture.slx can be loaded
% in the current MATLAB release (e.g. R2022a, R2022b, R2026b).
% If the model was saved in a newer release, it catches the release error,
% removes the incompatible binary, and rebuilds it via build_battnn_simulink_model.m.
%
% Returns:
%   ok: true if Simulink is licensed and model is ready/loaded; false otherwise.

ok = false;
matlab_root = fileparts(mfilename('fullpath'));
model_name = 'BattNN_Simulink_Architecture';
slx_path = fullfile(matlab_root, [model_name, '.slx']);

% 1. Check if Simulink license is available
if ~license('test', 'Simulink')
    fprintf('  [NOTE] Simulink license is not available in this MATLAB environment.\n');
    fprintf('         Continuing with pure-MATLAB neural simulation & verification.\n');
    return;
end

% 2. Attempt to load the existing .slx model
try
    if bdIsLoaded(model_name)
        close_system(model_name, 0);
    end
    load_system(slx_path);
    ok = true;
    fprintf('  [OK] Simulink model loaded successfully: %s\n', slx_path);
catch ME
    fprintf('  [WARN] Could not load %s (%s)\n', slx_path, ME.message);
    fprintf('         Rebuilding model natively for MATLAB %s...\n', version('-release'));
    
    % Delete existing release-incompatible .slx
    if exist(slx_path, 'file')
        try
            delete(slx_path);
        catch
            % If locked, attempt close
            close_system(model_name, 0);
            delete(slx_path);
        end
    end
    
    % Rebuild model natively using build_battnn_simulink_model
    try
        build_battnn_simulink_model();
        if bdIsLoaded(model_name)
            ok = true;
            fprintf('  [OK] Simulink model successfully rebuilt and loaded for %s.\n', version('-release'));
        else
            load_system(slx_path);
            ok = true;
            fprintf('  [OK] Simulink model rebuilt and loaded: %s\n', slx_path);
        end
    catch ME_build
        fprintf('  [WARN] Simulink build failed: %s\n', ME_build.message);
        fprintf('         Continuing with pure-MATLAB scripts.\n');
        ok = false;
    end
end
end
