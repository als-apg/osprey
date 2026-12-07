classdef mml_record_credential
%MML_RECORD_CREDENTIAL The credential marker of the typed record.
%
%   M = MML_RECORD_CREDENTIAL(SITE) stands for a value that was masked
%   because it holds a credential. SITE is the id of the credential site, a
%   non-empty char row. The writer records M as {"$credential": SITE}, with
%   no other key, and the reader returns an MML_RECORD_CREDENTIAL for it. It
%   is the only lossy entry of the record: the masked value is never written.
%
%   See also MML_RECORD_DUMPS, MML_RECORD_LOADS.

    properties (SetAccess = immutable)
        %SITE The id of the credential site.
        Site
    end

    methods
        function obj = mml_record_credential(site)
            if nargin < 1 || ~ischar(site) || isempty(site) || size(site, 1) ~= 1
                error('mml_record:credential', ...
                    'a credential marker needs the site id as a non-empty char row');
            end
            obj.Site = site;
        end
    end
end
